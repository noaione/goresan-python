//! OGSOX v2: three small convolutional backbones over 256² tiles and a
//! five-fold page head.
//!
//! Ported from post-processor's scalar engine (5cb6892), without its SIMD
//! kernels.  Pixels are read at native resolution, straight from interleaved
//! RGB or RGBA.
//!
//! Every backbone starts by reducing 4x4 pixel blocks, so `StemBlock`s are
//! computed once per block and shared by the backbones and by overlapping
//! tiles.  Tiles of one solid colour are answered once per colour.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;

use crate::error::{Error, Result};
use crate::rgb::interleaved_len;
use crate::weights;

mod backbones;
mod gray;
mod simd;

use backbones::{
    Avx8, Blocks, Head, Mode, Moments, Scratch, SharedRows, StructV2, TILE_BLOCKS, TILE_CELLS,
    Tile, Turbo,
};
pub use backbones::{FOLDS, VECTOR};
pub use gray::{is_low_chroma, is_tinted_gray};

/// Tile edge in pixels.  Smaller pages are padded to it with their edge.
pub const TILE: usize = 256;
/// Distance between exact overlapping tiles.  The last one is moved back to
/// fit the page.
pub const STRIDE: usize = 208;
/// Non-overlapping primary stride.  Pages near a decision boundary re-run
/// with overlapping [`STRIDE`] tiles.
const STRIDE_FAST: usize = 256;
/// A page scoring at least this is a colour page.
pub const THRESHOLD: f32 = -0.804_276;
/// Channel differences up to this are taken for JPEG noise.
pub const NOISE_FLOOR: u8 = 8;
/// How many pixels may exceed [`NOISE_FLOOR`] on a page that is still gray.
pub const NOISE_STRAYS: usize = 4;
/// Pages scoring at least this are colour even if they look like tinted gray.
pub const TINT_RESCUE_MAX_SCORE: f32 = 0.75;

const BLOCK: usize = 4;

/// The backbones and page head of OGSOX v2.
#[derive(Debug, Clone)]
pub struct OgsoxV2Model {
    avx8: Avx8,
    turbo: Turbo,
    struct_v2: StructV2,
    head: Head,
}

impl OgsoxV2Model {
    pub(crate) fn read(reader: &mut weights::Reader) -> Result<Self> {
        Ok(Self {
            avx8: Avx8::read(reader)?,
            turbo: Turbo::read(reader)?,
            struct_v2: StructV2::read(reader)?,
            head: Head::read(reader)?,
        })
    }
}

/// One page's verdict.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OgsoxV2Prediction {
    /// Mean of the fold scores, in `[-1, 1]`.
    pub score: f32,
    /// `score >= THRESHOLD`, unless the page is a tinted gray.
    pub is_color: bool,
    /// Distance from [`THRESHOLD`] as a percentage, never rounded.
    pub confidence: f64,
    /// True when no pixel was more than noise away from gray, so the model
    /// did not run and `score` is zero.
    pub fast_gray: bool,
    /// True when the model saw colour but the page is gray art under a uniform
    /// tint.  `score` and `confidence` still describe the overruled verdict.
    pub tinted_gray: bool,
    /// The score of each calibrated fold.
    pub fold_scores: [f32; FOLDS],
}

impl OgsoxV2Prediction {
    /// Derive the label and confidence from the fold scores.
    pub fn from_folds(fold_scores: [f32; FOLDS]) -> Self {
        let score = fold_scores.iter().sum::<f32>() / FOLDS as f32;
        // Distances are measured before the head's tanh.  Gray scores crowd
        // into [-1, THRESHOLD], so they saturate over a shorter distance.
        let logit = |score: f32| f64::from(score).clamp(-0.99999, 0.99999).atanh();
        let distance = logit(score) - logit(THRESHOLD);
        let scale = if distance >= 0.0 { 2.0 } else { -0.65 };
        let confidence = if score.is_finite() {
            (distance / scale).min(1.0) * 100.0
        } else {
            0.0
        };
        Self {
            score,
            // A gray verdict this close to the threshold is a coin toss, and
            // dropping real colour is the worse mistake.
            is_color: score >= THRESHOLD || confidence < 0.5,
            confidence,
            fast_gray: false,
            tinted_gray: false,
            fold_scores,
        }
    }

    /// The verdict for a page with nothing but noise in its chroma.
    #[must_use]
    pub fn fast_gray() -> Self {
        Self {
            score: 0.0,
            is_color: false,
            confidence: 100.0,
            fast_gray: true,
            tinted_gray: false,
            fold_scores: [0.0; FOLDS],
        }
    }
}

/// Fold scores near the decision threshold or the tint rescue cutoff are
/// recomputed with overlapping tiles and exact float32 kernels.
const SEAM_RECHECK_MIN: f32 = -0.95;
const SEAM_RECHECK_MAX: f32 = -0.75;
const TINT_RECHECK_MIN: f32 = 0.65;
const TINT_RECHECK_MAX: f32 = 0.85;

fn score_page(model: &OgsoxV2Model, page: &Page, stride: usize, mode: Mode) -> [f32; FOLDS] {
    let features = tile_vectors_config(model, page, stride, mode);
    model.head.eval(&features)
}

fn in_recheck_band(score: f32) -> bool {
    (SEAM_RECHECK_MIN..=SEAM_RECHECK_MAX).contains(&score)
        || (TINT_RECHECK_MIN..=TINT_RECHECK_MAX).contains(&score)
}

/// Classify interleaved RGB or RGBA pixels, ignoring alpha.
pub fn detect(
    model: &OgsoxV2Model,
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
) -> Result<OgsoxV2Prediction> {
    interleaved_len(pixels, width, height, channels)?;
    if is_low_chroma(pixels, channels, NOISE_FLOOR, NOISE_STRAYS) {
        return Ok(OgsoxV2Prediction::fast_gray());
    }
    let page = Page::padded(pixels, width, height, channels)?;
    let mut folds = score_page(model, &page, STRIDE_FAST, Mode::Fast);
    let score = folds.iter().sum::<f32>() / FOLDS as f32;
    if in_recheck_band(score) {
        let needs_overlap = page.width > TILE + STRIDE || page.height > TILE + STRIDE;
        let quantized = cfg!(target_arch = "aarch64");
        if needs_overlap || quantized {
            folds = score_page(model, &page, STRIDE, Mode::Fp32);
        }
    }
    let mut prediction = OgsoxV2Prediction::from_folds(folds);
    if prediction.is_color
        && prediction.score < TINT_RESCUE_MAX_SCORE
        && is_tinted_gray(pixels, width, height, channels)
    {
        prediction.is_color = false;
        prediction.tinted_gray = true;
    }
    Ok(prediction)
}

/// Run only the network and return the fold scores, without the gray checks.
pub fn score(
    model: &OgsoxV2Model,
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
) -> Result<[f32; FOLDS]> {
    interleaved_len(pixels, width, height, channels)?;
    let page = Page::padded(pixels, width, height, channels)?;
    Ok(score_page(model, &page, STRIDE, Mode::Fp32))
}

/// What the head reads: one row per tile, in row-major tile order, holding the
/// `struct_v2`, `turbo` and `avx8` embeddings, each followed by its logit.
///
/// `tools/ogsox_v2_onnx.py` compares these with ONNX Runtime.
pub fn tile_features(
    model: &OgsoxV2Model,
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
) -> Result<Vec<[f32; VECTOR]>> {
    interleaved_len(pixels, width, height, channels)?;
    let page = Page::padded(pixels, width, height, channels)?;
    Ok(tile_vectors_config(model, &page, STRIDE, Mode::Fp32))
}

/// Interleaved pixels at least one tile in size.
struct Page<'a> {
    pixels: Cow<'a, [u8]>,
    width: usize,
    height: usize,
    channels: usize,
}

impl<'a> Page<'a> {
    /// Repeat the last column and row until a tile fits.
    fn padded(pixels: &'a [u8], width: usize, height: usize, channels: usize) -> Result<Self> {
        let (padded_width, padded_height) = (width.max(TILE), height.max(TILE));
        let pixels = if (padded_width, padded_height) == (width, height) {
            Cow::Borrowed(pixels)
        } else {
            let length = padded_width
                .checked_mul(padded_height)
                .and_then(|count| count.checked_mul(channels))
                .ok_or_else(|| Error::DimensionOverflow {
                    detail: format!("padding {width}x{height} to a tile overflows usize"),
                })?;
            let mut padded = Vec::with_capacity(length);
            for row in pixels.chunks_exact(width * channels) {
                padded.extend_from_slice(row);
                for _ in width..padded_width {
                    padded.extend_from_slice(&row[row.len() - channels..]);
                }
            }
            let last_row = padded.len() - padded_width * channels;
            for _ in height..padded_height {
                padded.extend_from_within(last_row..last_row + padded_width * channels);
            }
            Cow::Owned(padded)
        };
        Ok(Self {
            pixels,
            width: padded_width,
            height: padded_height,
            channels,
        })
    }
}

fn tile_starts(length: usize, stride: usize) -> Vec<usize> {
    let last = length - TILE;
    let mut starts: Vec<_> = (0..last).step_by(stride).collect();
    starts.push(last);
    starts
}

struct Session {
    tile: Blocks,
    above: Blocks,
    below: Blocks,
    /// See [`SharedRows`], per tile column.
    shared: Vec<Option<SharedRows>>,
    scratch: Scratch,
    solids: HashMap<[u8; 3], [f32; VECTOR]>,
}

impl Session {
    fn new() -> Self {
        Self {
            tile: Blocks::default(),
            above: Blocks::default(),
            below: Blocks::default(),
            shared: Vec::new(),
            scratch: Scratch::new(),
            solids: HashMap::new(),
        }
    }
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

fn tile_vectors_config(
    model: &OgsoxV2Model,
    page: &Page,
    stride: usize,
    mode: Mode,
) -> Vec<[f32; VECTOR]> {
    SESSION.with(|session| {
        let mut session = session.borrow_mut();
        let session = session.get_or_insert_with(Session::new);
        tile_vectors_with(model, page, stride, mode, session)
    })
}

fn tile_vectors_with(
    model: &OgsoxV2Model,
    page: &Page,
    stride: usize,
    mode: Mode,
    session: &mut Session,
) -> Vec<[f32; VECTOR]> {
    let (rows, columns) = (
        tile_starts(page.height, stride),
        tile_starts(page.width, stride),
    );
    let Session {
        tile,
        above,
        below,
        shared,
        scratch,
        solids,
    } = session;
    shared.clear();
    shared.resize(columns.len(), None);
    solids.clear();
    tile.resize(TILE_CELLS);

    let mut vectors = Vec::with_capacity(rows.len() * columns.len());
    for (row, &y) in rows.iter().enumerate() {
        // Tiles reuse the blocks they share with their neighbours.  Only one
        // tile and the rows shared with the next one are kept, not a page-wide
        // band, so the backbones read their input from the L2 cache.
        let top = shared_blocks(&rows, row);
        let bottom = shared_blocks(&rows, row + 1);
        std::mem::swap(above, below);
        if top != STRIDE / BLOCK {
            shared.fill(None);
        }
        below.resize(columns.len() * bottom * TILE_BLOCKS);
        for (column, &x) in columns.iter().enumerate() {
            let left = shared_blocks(&columns, column);
            // Rows shared with the tile above are read where that tile left
            // them, and rows shared with the one below are written where it
            // will look for them.
            let kept = TILE_BLOCKS - bottom;
            let (upper, lower) = (band(column, top).start, band(column, bottom).start);
            for block_y in 0..TILE_BLOCKS {
                let from = upper + block_y * TILE_BLOCKS;
                let (out, at, before) = if block_y >= kept {
                    let at = lower + (block_y - kept) * TILE_BLOCKS;
                    if block_y < top {
                        below.copy_from(at, above, from..from + TILE_BLOCKS);
                        continue;
                    }
                    (&mut *below, at, bottom * TILE_BLOCKS)
                } else if block_y < top {
                    continue;
                } else {
                    (&mut *tile, block_y * TILE_BLOCKS, 0)
                };
                let end = at + TILE_BLOCKS;
                if left > 0 {
                    // The tile to the left ends with the blocks this one starts
                    // with.
                    out.copy_within(end - before - left..end - before, at);
                }
                let from = (x + left * BLOCK, y + block_y * BLOCK);
                stem_row(model, page, from, out, at + left..end);
            }
            let tile: Tile<'_> = std::array::from_fn(|block_y| {
                if block_y >= kept {
                    below.row(lower + (block_y - kept) * TILE_BLOCKS)
                } else if block_y < top {
                    above.row(upper + block_y * TILE_BLOCKS)
                } else {
                    tile.row(block_y * TILE_BLOCKS)
                }
            });
            let shared = &mut shared[column];
            let vector = match solid_color(&tile) {
                Some(color) => {
                    // An answer from the map leaves nothing to share.
                    *shared = None;
                    *solids
                        .entry(color)
                        .or_insert_with(|| tile_vector_mode(model, &tile, &mut None, mode, scratch))
                }
                None => tile_vector_mode(model, &tile, shared, mode, scratch),
            };
            vectors.push(vector);
        }
    }
    vectors
}

/// How many blocks the tile at `starts[index]` shares with the one before it.
/// Tiles moved back to fit the page may be off its block grid and share none.
fn shared_blocks(starts: &[usize], index: usize) -> usize {
    match (index.checked_sub(1), starts.get(index)) {
        (Some(before), Some(&start)) if (start - starts[before]).is_multiple_of(BLOCK) => {
            TILE_BLOCKS - (start - starts[before]) / BLOCK
        }
        _ => 0,
    }
}

/// Where the `height` shared rows of a tile column are kept.
fn band(column: usize, height: usize) -> Range<usize> {
    let length = height * TILE_BLOCKS;
    column * length..(column + 1) * length
}

fn solid_color(tile: &Tile<'_>) -> Option<[u8; 3]> {
    let color = tile[0].facts[0].solid;
    color.filter(|_| {
        tile.iter()
            .all(|row| row.facts.iter().all(|facts| facts.solid == color))
    })
}

#[cfg(test)]
fn tile_vector(
    model: &OgsoxV2Model,
    tile: &Tile<'_>,
    shared: &mut Option<SharedRows>,
    scratch: &mut Scratch,
) -> [f32; VECTOR] {
    tile_vector_mode(model, tile, shared, Mode::Fp32, scratch)
}

fn tile_vector_mode(
    model: &OgsoxV2Model,
    tile: &Tile<'_>,
    shared: &mut Option<SharedRows>,
    mode: Mode,
    scratch: &mut Scratch,
) -> [f32; VECTOR] {
    let mut vector = [0.0; VECTOR];
    let moments = Moments::new(tile);
    // `struct_v2` last: its buffers push the tile out of the L2 cache.
    model
        .avx8
        .eval(tile, &moments, mode, shared, scratch, &mut vector[98..]);
    model
        .turbo
        .eval(tile, &moments, mode, scratch, &mut vector[33..98]);
    model
        .struct_v2
        .eval(tile, &moments, mode, scratch, &mut vector[..33]);
    // The graph's own guard between the backbones and the head.
    vector.map(|value| {
        if value.is_nan() {
            0.0
        } else if value.is_infinite() {
            65_000.0f32.copysign(value)
        } else {
            value
        }
    })
}

/// Reduce a row of 4x4 pixel blocks starting at `(x, y)` into `slots`, of which
/// there are at most 64.
fn stem_row(
    model: &OgsoxV2Model,
    page: &Page,
    (x, y): (usize, usize),
    out: &mut Blocks,
    slots: Range<usize>,
) {
    simd::stem_row(
        &page.pixels,
        page.width,
        page.channels,
        x,
        y,
        &model.avx8.stem,
        &model.struct_v2.stem,
        out.row_mut(slots),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Model, Prediction};

    fn page(width: usize, height: usize, color: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
        (0..width * height)
            .flat_map(|i| color(i % width, i / width))
            .collect()
    }

    fn gray(value: usize) -> [u8; 3] {
        [value as u8; 3]
    }

    /// A model with small arbitrary weights, for tests of the plumbing.
    fn arbitrary_model() -> OgsoxV2Model {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut bytes = Vec::new();
        for _ in 0..weights::OGSOX_V2_FLOATS {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let value = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        OgsoxV2Model::read(&mut weights::Reader::new("test", &bytes)).expect("weights")
    }

    #[test]
    fn tiles_cover_the_page_once_each() {
        assert_eq!(tile_starts(256, STRIDE), [0]);
        assert_eq!(tile_starts(257, STRIDE), [0, 1]);
        assert_eq!(tile_starts(464, STRIDE), [0, 208]);
        assert_eq!(tile_starts(700, STRIDE), [0, 208, 416, 444]);
        assert_eq!(tile_starts(464, STRIDE_FAST), [0, 208]);
        assert_eq!(tile_starts(700, STRIDE_FAST), [0, 256, 444]);
    }

    #[test]
    fn shared_blocks_match_tiles_reduced_on_their_own() {
        // Both sizes on the block grid and off it, and tiles moved back by less
        // than a full stride.
        let model = arbitrary_model();
        for (width, height) in [(301, 700), (304, 701), (564, 520)] {
            let pixels = page(width, height, |x, y| {
                [(x * 3 + y) as u8, (y * 5) as u8, (x ^ y) as u8]
            });
            let page = Page::padded(&pixels, width, height, 3).expect("page");
            let mut scratch = Scratch::new();
            let mut tile = Blocks::default();
            tile.resize(TILE_CELLS);
            for stride in [STRIDE, STRIDE_FAST] {
                let mut expected = Vec::new();
                for y in tile_starts(height, stride) {
                    for x in tile_starts(width, stride) {
                        for dy in 0..TILE_BLOCKS {
                            let slots = dy * TILE_BLOCKS..(dy + 1) * TILE_BLOCKS;
                            stem_row(&model, &page, (x, y + dy * BLOCK), &mut tile, slots);
                        }
                        let tile = std::array::from_fn(|y| tile.row(y * TILE_BLOCKS));
                        expected.push(tile_vector(&model, &tile, &mut None, &mut scratch));
                    }
                }
                assert_eq!(
                    tile_vectors_config(&model, &page, stride, Mode::Fp32),
                    expected,
                    "{width}x{height} stride {stride}"
                );
            }
        }
    }

    #[test]
    fn padding_repeats_the_edge_and_alpha_is_ignored() {
        let model = arbitrary_model();
        let color = |x: usize, y: usize| [(x * 7) as u8, (y * 3) as u8, (x + y) as u8];
        let small = page(120, 90, color);
        let expected = score(&model, &small, 120, 90, 3).expect("small");
        let full = page(256, 256, |x, y| color(x.min(119), y.min(89)));
        assert_eq!(score(&model, &full, 256, 256, 3), Ok(expected));
        let rgba: Vec<_> = small
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, &[r, g, b])| [r, g, b, i as u8])
            .collect();
        assert_eq!(score(&model, &rgba, 120, 90, 4), Ok(expected));
    }

    #[test]
    fn bad_frames_are_rejected() {
        let model = arbitrary_model();
        for (length, width, height, channels) in [
            (0, 0, 10, 3),
            (0, 10, 0, 3),
            (10, 10, 10, 3),
            (301, 10, 10, 3),
            (100, 10, 10, 1),
            (0, usize::MAX, 2, 3),
        ] {
            let pixels = vec![0; length];
            assert!(detect(&model, &pixels, width, height, channels).is_err());
            assert!(score(&model, &pixels, width, height, channels).is_err());
        }
    }

    #[test]
    fn confidence_is_anchored_on_the_threshold() {
        let predict = |score| OgsoxV2Prediction::from_folds([score; FOLDS]);
        for (score, is_color, confidence) in [
            (THRESHOLD, true, 0.0..=0.1),
            // Too close to call, so it stays colour.
            (-0.8045, true, 0.0..=0.5),
            (-0.8955, false, 50.0..=55.0),
            (-0.96, false, 100.0..=100.0),
            (-0.1732, true, 44.0..=50.0),
            (0.75, true, 100.0..=100.0),
            (f32::NAN, true, 0.0..=0.0),
        ] {
            let prediction = predict(score);
            assert_eq!(prediction.is_color, is_color, "{score}");
            assert!(
                confidence.contains(&prediction.confidence),
                "{prediction:?}"
            );
        }
    }

    fn released_model() -> OgsoxV2Model {
        let directory = std::env::var("GORESAN_TEST_MODELS").expect("GORESAN_TEST_MODELS");
        let path = std::path::Path::new(&directory).join("ogsox-v2.mclrpack");
        match Model::from_file(path).expect("model") {
            Model::OgsoxV2(model) => *model,
            model => panic!("expected OGSOX v2, got {}", model.family()),
        }
    }

    /// Fold scores of the source ONNX graphs under ONNX Runtime, as recorded
    /// by post-processor.
    #[test]
    #[ignore = "needs ogsox-v2.mclrpack in GORESAN_TEST_MODELS"]
    fn scores_match_onnx_runtime() {
        let subtle = |x: usize, y: usize| {
            let v = ((x * 5 + y * 7) % 180 + 40) as u8;
            if (20..60).contains(&x) && (20..60).contains(&y) {
                [v.saturating_add(10), v, v.saturating_sub(8)]
            } else if (270..295).contains(&x) && (245..270).contains(&y) {
                [v.saturating_add(12), v, v.saturating_sub(6)]
            } else {
                [v; 3]
            }
        };
        let solid = |x: usize, y: usize| match (x, y) {
            (260..276, 260..276) => [220, 30, 40],
            (220..320, 220..320) => gray((x * 7 + y * 11) % 200 + 20),
            _ => [255; 3],
        };
        let small = |x: usize, y: usize| match (x, y) {
            (50..80, 20..40) => [40, 210, 230],
            _ => gray((x * 2 + y) & 0xff),
        };
        let unaligned = |x: usize, y: usize| match (x, y) {
            (260..299, 240..275) => [230, 80, 30],
            _ => gray(((x * 3 + y * 5) / 4) & 0xff),
        };
        let cases = [
            (
                "neutral gray",
                (300, 300, page(300, 300, |_, _| [128; 3])),
                [
                    -0.884_419_6,
                    -0.918_104,
                    -0.858_257_8,
                    -0.887_399,
                    -0.929_335_5,
                ],
            ),
            (
                "vivid red",
                (300, 300, page(300, 300, |_, _| [255, 0, 0])),
                [
                    0.999_890_2,
                    0.999_950_2,
                    0.999_333_7,
                    0.999_759_7,
                    0.999_989_6,
                ],
            ),
            (
                "smaller than a tile",
                (120, 90, page(120, 90, small)),
                [
                    0.999_964_4,
                    0.999_975_2,
                    0.999_427_8,
                    0.999_946_4,
                    0.999_997_9,
                ],
            ),
            (
                "off the block grid",
                (301, 277, page(301, 277, unaligned)),
                [
                    0.999_940_7,
                    0.999_930_9,
                    0.999_629,
                    0.999_848_5,
                    0.999_990_3,
                ],
            ),
            (
                "subtle",
                (301, 277, page(301, 277, subtle)),
                [
                    -0.694_533_2,
                    -0.705_628_6,
                    -0.574_303_8,
                    -0.631_977_2,
                    -0.686_612_4,
                ],
            ),
            (
                "solid margins",
                (512, 512, page(512, 512, solid)),
                [0.999_964_1, 0.999_940_2, 0.999_7, 0.999_824_8, 0.999_994_3],
            ),
        ];
        let model = released_model();
        for (name, (width, height, pixels), expected) in cases {
            let folds = score(&model, &pixels, width, height, 3).expect("score");
            for (fold, expected) in folds.iter().zip(expected) {
                let difference: f32 = fold - expected;
                assert!(difference.abs() <= 1e-4, "{name}: {folds:?}");
            }
        }
    }

    #[test]
    #[ignore = "needs ogsox-v2.mclrpack in GORESAN_TEST_MODELS"]
    fn gray_checks_bracket_the_released_model() {
        let model = Model::OgsoxV2(Box::new(released_model()));
        let detect = |pixels: &[u8]| match model.detect(pixels, 128, 128, 3).expect("detect") {
            Prediction::OgsoxV2(prediction) => prediction,
            prediction => panic!("{prediction:?}"),
        };
        let noise = detect(&page(128, 128, |x, y| match (x + y) % 2 {
            0 => [183, 180, 178],
            _ => [180; 3],
        }));
        assert!(noise.fast_gray && !noise.is_color);

        let gentle = detect(&page(128, 128, |x, y| match (y < 64, (x + y) % 3) {
            (true, 0) => [32, 29, 24],
            (true, _) => [242, 237, 226],
            (false, _) => [242, 237, 226],
        }));
        assert!((THRESHOLD..TINT_RESCUE_MAX_SCORE).contains(&gentle.score));
        assert!(gentle.tinted_gray && !gentle.is_color && gentle.confidence > 0.0);

        let strong = page(128, 128, |_, y| match y {
            0..64 => [36, 30, 24],
            _ => [242, 232, 218],
        });
        assert!(is_tinted_gray(&strong, 128, 128, 3));
        let strong = detect(&strong);
        assert!(strong.score >= TINT_RESCUE_MAX_SCORE && strong.is_color);

        let neutral_ink = detect(&page(128, 128, |_, y| match y {
            0..64 => [16; 3],
            _ => [242, 224, 198],
        }));
        assert!(neutral_ink.is_color && !neutral_ink.tinted_gray);
    }
}
