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
mod scan;
mod simd;

use backbones::{
    Avx8, Blocks, Head, Mode, Moments, Scratch, SharedRows, StemBlock, StructV2, TILE_BLOCKS,
    TILE_CELLS, Tile, Turbo,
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
    /// Packed fixed-point weights for the two 3 -> 8 stems.
    joint_q13: Option<simd::JointStemQ13>,
    /// The released weights pass the calibrated turbo-only early-exit gates.
    cascade_enabled: bool,
}

impl OgsoxV2Model {
    pub(crate) fn read(reader: &mut weights::Reader) -> Result<Self> {
        let avx8 = Avx8::read(reader)?;
        let turbo = Turbo::read(reader)?;
        let struct_v2 = StructV2::read(reader)?;
        let head = Head::read(reader)?;
        let joint_q13 = simd::JointStemQ13::from_stems(&avx8.stem, &struct_v2.stem);
        Ok(Self {
            avx8,
            turbo,
            struct_v2,
            head,
            joint_q13,
            cascade_enabled: false,
        })
    }

    pub(crate) fn set_cascade_enabled(&mut self, enabled: bool) {
        self.cascade_enabled = enabled;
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
    /// The score of each calibrated fold.  Clear early-exit pages report the
    /// same ±0.9999 score in every fold.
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
/// A `STRIDE = 256` seam only needs an overlapping re-check when a block near
/// it has more than this chroma; quiet seams cannot change the score enough.
const SEAM_CHROMA_MIN: u16 = 10;
/// Re-run exact FP32 when a fast overlapping pass lands this close to the
/// decision or tint boundary, allowing most re-checks to stay quantized.
const SEAM_FP32_MIN: f32 = -0.84;
const SEAM_FP32_MAX: f32 = -0.77;
const TINT_FP32_MIN: f32 = 0.68;
const TINT_FP32_MAX: f32 = 0.82;

#[derive(Clone, Copy, Default)]
struct SeamEdges {
    left: bool,
    right: bool,
    top: bool,
    bottom: bool,
}

impl SeamEdges {
    #[inline]
    const fn any(self) -> bool {
        self.left || self.right || self.top || self.bottom
    }
}

struct SeamAxisFlags {
    prev: Vec<bool>,
    next: Vec<bool>,
}

fn seam_axis_flags(starts: &[usize]) -> SeamAxisFlags {
    let mut prev = vec![false; starts.len()];
    let mut next = vec![false; starts.len()];
    for i in 0..starts.len().saturating_sub(1) {
        if starts[i + 1] - starts[i] > STRIDE {
            next[i] = true;
            prev[i + 1] = true;
        }
    }
    SeamAxisFlags { prev, next }
}

fn tile_seam(x_seams: &SeamAxisFlags, y_seams: &SeamAxisFlags, ix: usize, iy: usize) -> SeamEdges {
    SeamEdges {
        left: x_seams.prev[ix],
        right: x_seams.next[ix],
        top: y_seams.prev[iy],
        bottom: y_seams.next[iy],
    }
}

#[derive(Clone, Copy)]
struct TilePos {
    x: usize,
    y: usize,
}

fn average_folds(folds: &[f32; FOLDS]) -> f32 {
    folds.iter().sum::<f32>() / FOLDS as f32
}

fn score_page(
    model: &OgsoxV2Model,
    page: &Page,
    stride: usize,
    mode: Mode,
    reuse_turbo: Option<&[[f32; VECTOR]]>,
) -> [f32; FOLDS] {
    let features = tile_vectors_config_reuse(model, page, stride, mode, reuse_turbo);
    model.head.eval(&features)
}

/// Native-resolution tile budget for pages with many non-solid tiles.
const HI_RES_NON_SOLID_BUDGET: usize = 80;
const HI_RES_TOP_CHROMA_K: usize = 20;
const HI_RES_RANK_CHROMA_MIN: u8 = 8;
const HI_RES_COLOR_CHROMA_MIN: u8 = 16;
const HI_RES_SAFE_GRAY_MAX: f32 = -0.95;
const HI_RES_SAFE_COLOR_MIN: f32 = 0.25;
const HI_RES_TINT_CHECK_MIN: f32 = 0.45;

/// Calibrated turbo-only early-exit thresholds for the released weights.
const FAST_COLOR_MIN_LOGIT: f32 = 0.60;
const FAST_GRAY_AVG_LOGIT: f32 = -1.10;
const FAST_GRAY_MAX_LOGIT: f32 = -0.85;
const FAST_GRAY_MAX_CHROMA: u16 = 36;
const FAST_COLOR_SCORE: f32 = 0.9999;
const FAST_GRAY_SCORE: f32 = -0.9999;

fn turbo_head_is_fast_color(head: backbones::TurboHeadScore) -> bool {
    head.avg_logit.is_finite()
        && head.min_logit.is_finite()
        && head.min_logit >= FAST_COLOR_MIN_LOGIT
}

fn turbo_head_is_fast_gray(head: backbones::TurboHeadScore) -> bool {
    head.avg_logit.is_finite()
        && head.max_logit.is_finite()
        && head.avg_logit <= FAST_GRAY_AVG_LOGIT
        && head.max_logit <= FAST_GRAY_MAX_LOGIT
}

struct RankedTile {
    chroma: u8,
    idx: usize,
}

struct BudgetSelection {
    selected: Vec<usize>,
    in_subset: Vec<bool>,
    unselected_max_chroma: u8,
}

fn select_budget_tiles(
    n_patches: usize,
    non_solid_indices: &[usize],
    solid_indices: &[usize],
    tile_chroma: &[u8],
    mut ranked_chroma: Vec<RankedTile>,
    mut colorful_solid: Vec<RankedTile>,
) -> BudgetSelection {
    let n_non_solid = non_solid_indices.len();
    let n_solid = solid_indices.len();
    ranked_chroma.sort_unstable_by(|a, b| b.chroma.cmp(&a.chroma).then_with(|| a.idx.cmp(&b.idx)));
    let n_solid_pick = if n_solid > 0 {
        let target = ((HI_RES_NON_SOLID_BUDGET as u64) * (n_solid as u64)
            + (n_non_solid as u64) / 2)
            / (n_non_solid as u64);
        let target = if !colorful_solid.is_empty() {
            target.max(1)
        } else {
            target
        };
        target.min(n_solid as u64) as usize
    } else {
        0
    };

    let mut in_subset = vec![false; n_patches];
    let mut selected = Vec::with_capacity(HI_RES_NON_SOLID_BUDGET + n_solid_pick);
    for item in ranked_chroma.iter().take(HI_RES_TOP_CHROMA_K) {
        in_subset[item.idx] = true;
        selected.push(item.idx);
    }
    let rem_non_solid = HI_RES_NON_SOLID_BUDGET.saturating_sub(selected.len());
    if rem_non_solid > 0 && n_non_solid > 0 {
        for k in 0..rem_non_solid {
            let start = ((k as u64 * n_non_solid as u64) / rem_non_solid as u64) as usize;
            let mut pos = start;
            while in_subset[non_solid_indices[pos]] {
                pos = (pos + 1) % n_non_solid;
                if pos == start {
                    break;
                }
            }
            let idx = non_solid_indices[pos];
            if !in_subset[idx] {
                in_subset[idx] = true;
                selected.push(idx);
            }
        }
    }
    if n_solid_pick > 0 {
        let mut solid_added = 0usize;
        if !colorful_solid.is_empty() {
            colorful_solid
                .sort_unstable_by(|a, b| b.chroma.cmp(&a.chroma).then_with(|| a.idx.cmp(&b.idx)));
            for item in colorful_solid
                .iter()
                .take(n_solid_pick.min(HI_RES_TOP_CHROMA_K))
            {
                in_subset[item.idx] = true;
                selected.push(item.idx);
                solid_added += 1;
            }
        }
        let rem_solid = n_solid_pick.saturating_sub(solid_added);
        if rem_solid > 0 && n_solid > 0 {
            for k in 0..rem_solid {
                let start = ((k as u64 * n_solid as u64) / rem_solid as u64) as usize;
                let mut pos = start;
                while in_subset[solid_indices[pos]] {
                    pos = (pos + 1) % n_solid;
                    if pos == start {
                        break;
                    }
                }
                let idx = solid_indices[pos];
                if !in_subset[idx] {
                    in_subset[idx] = true;
                    selected.push(idx);
                }
            }
        }
    }
    selected.sort_unstable();
    let unselected_max_chroma = (0..n_patches)
        .filter(|&i| !in_subset[i])
        .map(|i| tile_chroma[i])
        .max()
        .unwrap_or(0);
    BudgetSelection {
        selected,
        in_subset,
        unselected_max_chroma,
    }
}

fn fill_direct_tile<'a>(
    model: &OgsoxV2Model,
    page: &Page,
    x: usize,
    y: usize,
    mode: Mode,
    ints_only: bool,
    tile: &'a mut Blocks,
) -> Tile<'a> {
    tile.resize(TILE_CELLS);
    for dy in 0..TILE_BLOCKS {
        let slots = dy * TILE_BLOCKS..(dy + 1) * TILE_BLOCKS;
        let from = (x, y + dy * BLOCK);
        if ints_only {
            stem_ints_row(page, from, tile.facts_row_mut(slots));
            continue;
        }
        stem_row(model, page, from, mode, tile, slots);
    }
    std::array::from_fn(|dy| tile.row(dy * TILE_BLOCKS))
}

fn solid_tile<'a>(model: &OgsoxV2Model, blocks: &'a mut Blocks, color: [u8; 3]) -> Tile<'a> {
    blocks.resize(TILE_BLOCKS);
    let block = StemBlock::solid(&model.avx8.stem, &model.struct_v2.stem, color);
    let mut row = blocks.row_mut(0..TILE_BLOCKS);
    for i in 0..TILE_BLOCKS {
        row.set(i, &block);
    }
    let row = blocks.row(0);
    [row; TILE_BLOCKS]
}

/// Budget the high-resolution page to `HI_RES_NON_SOLID_BUDGET` non-solid tiles
/// plus a proportional share of solid tiles.  Returns `None` when the page is
/// not large enough or a borderline result needs the normal full pass.
fn try_hi_res_budget(
    model: &OgsoxV2Model,
    page: &Page,
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
) -> Option<[f32; FOLDS]> {
    if !model.cascade_enabled {
        return None;
    }
    let ys = tile_starts(page.height, STRIDE_FAST);
    let xs = tile_starts(page.width, STRIDE_FAST);
    let nx = xs.len();
    let n_patches = ys.len() * nx;
    if n_patches <= HI_RES_NON_SOLID_BUDGET {
        return None;
    }

    let mut tile_solid = vec![None; n_patches];
    let mut tile_chroma = vec![0u8; n_patches];
    let mut non_solid_indices = Vec::new();
    let mut solid_indices = Vec::new();
    let mut page_max_chroma = 0u16;
    let mut colorful_tiles = 0usize;
    let mut ranked_chroma = Vec::new();
    let mut colorful_solid = Vec::new();
    for (iy, &ty) in ys.iter().enumerate() {
        for (ix, &tx) in xs.iter().enumerate() {
            let idx = iy * nx + ix;
            let info = scan::tile_scan(&page.pixels, page.width, page.channels, tx, ty);
            tile_solid[idx] = info.solid;
            tile_chroma[idx] = info.max_chroma;
            let c = info.max_chroma;
            page_max_chroma = page_max_chroma.max(u16::from(c));
            if c > HI_RES_COLOR_CHROMA_MIN {
                colorful_tiles += 1;
            }
            match info.solid {
                Some(_) => {
                    solid_indices.push(idx);
                    if c > HI_RES_RANK_CHROMA_MIN {
                        colorful_solid.push(RankedTile { chroma: c, idx });
                    }
                }
                None => {
                    non_solid_indices.push(idx);
                    if c > HI_RES_RANK_CHROMA_MIN {
                        ranked_chroma.push(RankedTile { chroma: c, idx });
                    }
                }
            }
        }
    }
    if non_solid_indices.len() <= HI_RES_NON_SOLID_BUDGET {
        return None;
    }

    let BudgetSelection {
        selected,
        in_subset,
        unselected_max_chroma,
    } = select_budget_tiles(
        n_patches,
        &non_solid_indices,
        &solid_indices,
        &tile_chroma,
        ranked_chroma,
        colorful_solid,
    );
    let unselected_chroma_safe = unselected_max_chroma <= HI_RES_RANK_CHROMA_MIN;

    SESSION.with(|session| {
        let mut borrowed = session.borrow_mut();
        let session = borrowed.get_or_insert_with(Session::new);
        let Session {
            tile,
            above: _,
            below: _,
            shared: _,
            scratch,
            solids,
            turbo_solids,
        } = session;
        solids.clear();
        turbo_solids.clear();

        let mut turbo_vectors = Vec::with_capacity(selected.len());
        let mut turbo_moments = Vec::with_capacity(selected.len());
        for &idx in &selected {
            let (iy, ix) = (idx / nx, idx % nx);
            let (tx, ty) = (xs[ix], ys[iy]);
            let (vector, moments) = match tile_solid[idx] {
                Some(color) => *turbo_solids.entry(color).or_insert_with(|| {
                    let mut out = [0.0f32; VECTOR];
                    let view = solid_tile(model, tile, color);
                    let (_, moments) =
                        tile_turbo_vector(model, &view, Mode::Fast, scratch, &mut out);
                    (out, moments)
                }),
                None => {
                    let mut out = [0.0f32; VECTOR];
                    let view = fill_direct_tile(model, page, tx, ty, Mode::Fast, true, tile);
                    let (_, moments) =
                        tile_turbo_vector(model, &view, Mode::Fast, scratch, &mut out);
                    (out, moments)
                }
            };
            turbo_vectors.push(vector);
            turbo_moments.push(moments);
        }

        let wide_color_coverage = colorful_tiles * 4 >= n_patches;
        let turbo_head = model.head.eval_turbo_partial(&turbo_vectors);
        if turbo_head_is_fast_color(turbo_head)
            && wide_color_coverage
            && !is_tinted_gray(pixels, width, height, channels)
        {
            return Some([FAST_COLOR_SCORE; FOLDS]);
        }
        if turbo_head_is_fast_gray(turbo_head)
            && page_max_chroma <= FAST_GRAY_MAX_CHROMA
            && unselected_chroma_safe
        {
            return Some([FAST_GRAY_SCORE; FOLDS]);
        }

        let mut vectors = vec![[0.0f32; VECTOR]; selected.len()];
        for (pos, &idx) in selected.iter().enumerate() {
            let (iy, ix) = (idx / nx, idx % nx);
            let (tx, ty) = (xs[ix], ys[iy]);
            let vector = match tile_solid[idx] {
                Some(color) => {
                    if let Some(cached) = solids.get(&color) {
                        *cached
                    } else {
                        let view = solid_tile(model, tile, color);
                        let vector = tile_vector_with_moments(
                            model,
                            &view,
                            Some(&turbo_moments[pos]),
                            &mut None,
                            Mode::Fast,
                            Some(&turbo_vectors[pos]),
                            scratch,
                        );
                        solids.insert(color, vector);
                        vector
                    }
                }
                None => {
                    let view = fill_direct_tile(model, page, tx, ty, Mode::Fast, false, tile);
                    tile_vector_with_moments(
                        model,
                        &view,
                        Some(&turbo_moments[pos]),
                        &mut None,
                        Mode::Fast,
                        Some(&turbo_vectors[pos]),
                        scratch,
                    )
                }
            };
            vectors[pos] = vector;
        }
        let folds = model.head.eval(&vectors);
        let bscore = folds.iter().sum::<f32>() / FOLDS as f32;
        let sparse_color_hit = bscore >= HI_RES_SAFE_GRAY_MAX && !wide_color_coverage;
        let unsafe_gray_exit = bscore < HI_RES_SAFE_GRAY_MAX && !unselected_chroma_safe;
        let near_raw_or_qa =
            !bscore.is_finite() || (HI_RES_SAFE_GRAY_MAX..=HI_RES_SAFE_COLOR_MIN).contains(&bscore);
        let near_tint_cutoff =
            bscore >= HI_RES_TINT_CHECK_MIN && is_tinted_gray(pixels, width, height, channels);
        if !sparse_color_hit && !unsafe_gray_exit && !near_raw_or_qa && !near_tint_cutoff {
            return Some(folds);
        }

        // Zero-waste escalation: keep the selected tiles' vectors and evaluate
        // only the tiles the budget skipped.
        let mut full = vec![[0.0f32; VECTOR]; n_patches];
        for (pos, &idx) in selected.iter().enumerate() {
            full[idx] = vectors[pos];
        }
        for (idx, slot) in full.iter_mut().enumerate() {
            if in_subset[idx] {
                continue;
            }
            let (iy, ix) = (idx / nx, idx % nx);
            let (tx, ty) = (xs[ix], ys[iy]);
            *slot = match tile_solid[idx] {
                Some(color) => {
                    if let Some(cached) = solids.get(&color) {
                        *cached
                    } else {
                        let view = solid_tile(model, tile, color);
                        let vector =
                            tile_vector_with(model, &view, &mut None, Mode::Fast, None, scratch);
                        solids.insert(color, vector);
                        vector
                    }
                }
                None => {
                    let view = fill_direct_tile(model, page, tx, ty, Mode::Fast, false, tile);
                    tile_vector_with(model, &view, &mut None, Mode::Fast, None, scratch)
                }
            };
        }
        Some(model.head.eval(&full))
    })
}

/// Whether any pixel near a non-overlapping `STRIDE = 256` seam has chroma
/// above `limit`.  Only called after a page lands in the seam re-check band,
/// so normal fast-path pages pay nothing for tracking seam blocks.
fn page_seam_exceeds(page: &Page, stride: usize, limit: u8) -> bool {
    const PIXEL_BAND: usize = 16;
    let ys = tile_starts(page.height, stride);
    let xs = tile_starts(page.width, stride);
    let x_seams = seam_axis_flags(&xs);
    let y_seams = seam_axis_flags(&ys);
    let channels = page.channels;
    let row_bytes = page.width * channels;
    let exceeds = |x0: usize, x1: usize, y0: usize, y1: usize| -> bool {
        let row_len = (x1 - x0) * channels;
        for y in y0..y1 {
            let start = y * row_bytes + x0 * channels;
            let row = &page.pixels[start..start + row_len];
            for px in row.chunks_exact(channels) {
                let (r, g, b) = (px[0], px[1], px[2]);
                if r.abs_diff(g) > limit || g.abs_diff(b) > limit || r.abs_diff(b) > limit {
                    return true;
                }
            }
        }
        false
    };
    for (iy, &ty) in ys.iter().enumerate() {
        for (ix, &tx) in xs.iter().enumerate() {
            let seam = tile_seam(&x_seams, &y_seams, ix, iy);
            if !seam.any() {
                continue;
            }
            if seam.left && exceeds(tx, tx + PIXEL_BAND, ty, ty + TILE) {
                return true;
            }
            if seam.right && exceeds(tx + TILE - PIXEL_BAND, tx + TILE, ty, ty + TILE) {
                return true;
            }
            if seam.top && exceeds(tx, tx + TILE, ty, ty + PIXEL_BAND) {
                return true;
            }
            if seam.bottom && exceeds(tx, tx + TILE, ty + TILE - PIXEL_BAND, ty + TILE) {
                return true;
            }
        }
    }
    false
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
    let mut tinted_cache: Option<bool> = None;
    let check_tinted = |cache: &mut Option<bool>| -> bool {
        *cache.get_or_insert_with(|| is_tinted_gray(pixels, width, height, channels))
    };

    let mut folds;
    let mut fast_features: Option<Vec<[f32; VECTOR]>> = None;
    if let Some(budget_folds) = try_hi_res_budget(model, &page, pixels, width, height, channels) {
        folds = budget_folds;
    } else {
        let mut reuse_turbo = None;
        let mut turbo_moments: Option<Vec<Moments>> = None;
        if model.cascade_enabled {
            let (turbo_vectors, max_chroma, moments) =
                tile_turbo_vectors_config(model, &page, STRIDE_FAST, Mode::Fast);
            turbo_moments = Some(moments);
            let turbo_head = model.head.eval_turbo_partial(&turbo_vectors);
            if turbo_head_is_fast_color(turbo_head) && !check_tinted(&mut tinted_cache) {
                return Ok(OgsoxV2Prediction::from_folds([FAST_COLOR_SCORE; FOLDS]));
            }
            if turbo_head_is_fast_gray(turbo_head) && max_chroma <= FAST_GRAY_MAX_CHROMA {
                return Ok(OgsoxV2Prediction::from_folds([FAST_GRAY_SCORE; FOLDS]));
            }
            reuse_turbo = Some(turbo_vectors);
        }
        let features = tile_vectors_config_reuse_full(
            model,
            &page,
            STRIDE_FAST,
            Mode::Fast,
            reuse_turbo.as_deref(),
            None,
            turbo_moments.as_deref(),
        );
        folds = model.head.eval(&features);
        fast_features = Some(features);
    }

    let score = average_folds(&folds);
    let needs_overlap = page.width > TILE + STRIDE || page.height > TILE + STRIDE;
    let quantized = simd::fast_mode_is_quantized();
    let seam_band = (SEAM_RECHECK_MIN..=SEAM_RECHECK_MAX).contains(&score);
    let tint_band = (TINT_RECHECK_MIN..=TINT_RECHECK_MAX).contains(&score);
    let recheck = if seam_band || tint_band {
        let tinted = check_tinted(&mut tinted_cache);
        if tint_band && tinted {
            Some((needs_overlap, TINT_FP32_MIN..=TINT_FP32_MAX))
        } else if seam_band && !tinted {
            Some((
                needs_overlap && page_seam_exceeds(&page, STRIDE_FAST, SEAM_CHROMA_MIN as u8),
                SEAM_FP32_MIN..=SEAM_FP32_MAX,
            ))
        } else {
            None
        }
    } else {
        None
    };
    if let Some((run_overlap, fp32_band)) = recheck {
        if run_overlap {
            let mut reuse = HashMap::new();
            if let Some(features) = fast_features.as_deref() {
                let ys = tile_starts(page.height, STRIDE_FAST);
                let xs = tile_starts(page.width, STRIDE_FAST);
                for (iy, &ty) in ys.iter().enumerate() {
                    for (ix, &tx) in xs.iter().enumerate() {
                        reuse.insert((tx, ty), features[iy * xs.len() + ix]);
                    }
                }
            }
            let features = tile_vectors_config_reuse_full(
                model,
                &page,
                STRIDE,
                Mode::Fast,
                None,
                Some(&reuse),
                None,
            );
            let fast_folds = model.head.eval(&features);
            if quantized && fp32_band.contains(&average_folds(&fast_folds)) {
                folds = score_page(model, &page, STRIDE, Mode::Fp32, None);
            } else {
                folds = fast_folds;
            }
        } else if quantized && fp32_band.contains(&score) {
            folds = score_page(model, &page, STRIDE_FAST, Mode::Fp32, None);
        }
    }

    let mut prediction = OgsoxV2Prediction::from_folds(folds);
    if prediction.is_color
        && prediction.score < TINT_RESCUE_MAX_SCORE
        && check_tinted(&mut tinted_cache)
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
    Ok(score_page(model, &page, STRIDE, Mode::Fp32, None))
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
    turbo_solids: HashMap<[u8; 3], ([f32; VECTOR], Moments)>,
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
            turbo_solids: HashMap::new(),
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
    tile_vectors_config_reuse(model, page, stride, mode, None)
}

fn tile_vectors_config_reuse(
    model: &OgsoxV2Model,
    page: &Page,
    stride: usize,
    mode: Mode,
    reuse_turbo: Option<&[[f32; VECTOR]]>,
) -> Vec<[f32; VECTOR]> {
    tile_vectors_config_reuse_full(model, page, stride, mode, reuse_turbo, None, None)
}

fn tile_vectors_config_reuse_full(
    model: &OgsoxV2Model,
    page: &Page,
    stride: usize,
    mode: Mode,
    reuse_turbo: Option<&[[f32; VECTOR]]>,
    reuse_full: Option<&HashMap<(usize, usize), [f32; VECTOR]>>,
    reuse_moments: Option<&[Moments]>,
) -> Vec<[f32; VECTOR]> {
    SESSION.with(|session| {
        let mut session = session.borrow_mut();
        let session = session.get_or_insert_with(Session::new);
        tile_vectors_with(
            model,
            page,
            stride,
            mode,
            reuse_turbo,
            reuse_full,
            reuse_moments,
            session,
        )
    })
}

/// Lay out every tile's stem blocks once and hand each tile to `visit`.
/// Neighbouring tiles share their overlapping blocks and are kept in a small
/// rolling band, not for the whole page.
#[allow(clippy::too_many_arguments)]
fn visit_tiles<R>(
    model: &OgsoxV2Model,
    page: &Page,
    stride: usize,
    tile: &mut Blocks,
    above: &mut Blocks,
    below: &mut Blocks,
    shared: &mut Vec<Option<SharedRows>>,
    mode: Mode,
    ints_only: bool,
    mut visit: impl FnMut(&TilePos, &Tile<'_>, Option<[u8; 3]>, &mut Option<SharedRows>) -> R,
) -> Vec<R> {
    let rows = tile_starts(page.height, stride);
    let columns = tile_starts(page.width, stride);
    shared.clear();
    shared.resize(columns.len(), None);
    tile.resize(TILE_CELLS);
    let mut flat = Blocks::default();
    let mut results = Vec::with_capacity(rows.len() * columns.len());
    for (row, &y) in rows.iter().enumerate() {
        let top = shared_blocks(&rows, row);
        let bottom = shared_blocks(&rows, row + 1);
        std::mem::swap(above, below);
        // The rows known from the tile above are those at a full stride.
        if top != TILE_BLOCKS - STRIDE / BLOCK {
            shared.fill(None);
        }
        below.resize(columns.len() * bottom * TILE_BLOCKS);
        for (column, &x) in columns.iter().enumerate() {
            let pos = TilePos { x, y };
            // No other tile reads the blocks of this one, so a solid tile
            // needs none.
            if bottom == 0
                && shared_blocks(&columns, column + 1) == 0
                && let Some(color) =
                    scan::solid_color(&page.pixels, page.width, page.channels, x, y)
            {
                let view = solid_tile(model, &mut flat, color);
                results.push(visit(&pos, &view, Some(color), &mut shared[column]));
                continue;
            }
            let left = shared_blocks(&columns, column);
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
                    out.copy_within(end - before - left..end - before, at);
                }
                let from = (x + left * BLOCK, y + block_y * BLOCK);
                if ints_only {
                    stem_ints_row(page, from, out.facts_row_mut(at + left..end));
                    continue;
                }
                stem_row(model, page, from, mode, out, at + left..end);
            }
            let view: Tile<'_> = std::array::from_fn(|block_y| {
                if block_y >= kept {
                    below.row(lower + (block_y - kept) * TILE_BLOCKS)
                } else if block_y < top {
                    above.row(upper + block_y * TILE_BLOCKS)
                } else {
                    tile.row(block_y * TILE_BLOCKS)
                }
            });
            let solid = solid_color(&view);
            results.push(visit(&pos, &view, solid, &mut shared[column]));
        }
    }
    results
}

#[allow(clippy::too_many_arguments)]
fn tile_vectors_with(
    model: &OgsoxV2Model,
    page: &Page,
    stride: usize,
    mode: Mode,
    reuse_turbo: Option<&[[f32; VECTOR]]>,
    reuse_full: Option<&HashMap<(usize, usize), [f32; VECTOR]>>,
    reuse_moments: Option<&[Moments]>,
    session: &mut Session,
) -> Vec<[f32; VECTOR]> {
    let Session {
        tile,
        above,
        below,
        shared,
        scratch,
        solids,
        ..
    } = session;
    solids.clear();
    let mut index = 0usize;
    visit_tiles(
        model,
        page,
        stride,
        tile,
        above,
        below,
        shared,
        mode,
        false,
        |pos, view, solid, slot| {
            if let Some(cached) = reuse_full.and_then(|map| map.get(&(pos.x, pos.y))) {
                *slot = None;
                index += 1;
                return *cached;
            }
            let reuse = reuse_turbo.map(|vectors| &vectors[index]);
            let moments = reuse_moments.map(|moments| &moments[index]);
            index += 1;
            match solid {
                Some(color) => {
                    *slot = None;
                    *solids.entry(color).or_insert_with(|| {
                        tile_vector_with_moments(
                            model, view, moments, &mut None, mode, reuse, scratch,
                        )
                    })
                }
                None => tile_vector_with_moments(model, view, moments, slot, mode, reuse, scratch),
            }
        },
    )
}

fn chroma_of_color([r, g, b]: [u8; 3]) -> u16 {
    u16::from(r.max(g).max(b) - r.min(g).min(b))
}

fn tile_chroma(tile: &Tile<'_>) -> u16 {
    let mut chroma = 0u16;
    for row in tile {
        for facts in row.facts {
            for (max_d, min_d) in facts.small[1].iter().zip(facts.small[2]) {
                let value = max_d.unsigned_abs().max(min_d.unsigned_abs());
                chroma = chroma.max(value);
            }
        }
    }
    chroma
}

fn tile_turbo_vector(
    model: &OgsoxV2Model,
    tile: &Tile<'_>,
    mode: Mode,
    scratch: &mut Scratch,
    out: &mut [f32; VECTOR],
) -> (u16, Moments) {
    let moments = Moments::new(tile);
    model
        .turbo
        .eval(tile, &moments, mode, scratch, &mut out[33..98]);
    (tile_chroma(tile), moments)
}

fn tile_turbo_vectors_config(
    model: &OgsoxV2Model,
    page: &Page,
    stride: usize,
    mode: Mode,
) -> (Vec<[f32; VECTOR]>, u16, Vec<Moments>) {
    SESSION.with(|session| {
        let mut session = session.borrow_mut();
        let session = session.get_or_insert_with(Session::new);
        let Session {
            tile,
            above,
            below,
            shared,
            scratch,
            turbo_solids,
            ..
        } = session;
        turbo_solids.clear();
        let mut max_chroma = 0u16;
        let mut all_moments = Vec::new();
        let vectors = visit_tiles(
            model,
            page,
            stride,
            tile,
            above,
            below,
            shared,
            mode,
            true,
            |_pos, view, solid, slot| {
                let (vector, chroma, moments) = match solid {
                    Some(color) => {
                        *slot = None;
                        let (vector, moments) = *turbo_solids.entry(color).or_insert_with(|| {
                            let mut out = [0.0f32; VECTOR];
                            let (_, moments) =
                                tile_turbo_vector(model, view, mode, scratch, &mut out);
                            (out, moments)
                        });
                        (vector, chroma_of_color(color), moments)
                    }
                    None => {
                        let mut out = [0.0f32; VECTOR];
                        let (chroma, moments) =
                            tile_turbo_vector(model, view, mode, scratch, &mut out);
                        (out, chroma, moments)
                    }
                };
                max_chroma = max_chroma.max(chroma);
                all_moments.push(moments);
                vector
            },
        );
        (vectors, max_chroma, all_moments)
    })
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
    tile_vector_with(model, tile, shared, Mode::Fp32, None, scratch)
}

fn tile_vector_with(
    model: &OgsoxV2Model,
    tile: &Tile<'_>,
    shared: &mut Option<SharedRows>,
    mode: Mode,
    reuse_turbo: Option<&[f32; VECTOR]>,
    scratch: &mut Scratch,
) -> [f32; VECTOR] {
    tile_vector_with_moments(model, tile, None, shared, mode, reuse_turbo, scratch)
}

fn tile_vector_with_moments(
    model: &OgsoxV2Model,
    tile: &Tile<'_>,
    moments: Option<&Moments>,
    shared: &mut Option<SharedRows>,
    mode: Mode,
    reuse_turbo: Option<&[f32; VECTOR]>,
    scratch: &mut Scratch,
) -> [f32; VECTOR] {
    let mut vector = [0.0; VECTOR];
    let moments = moments
        .copied()
        .unwrap_or_else(|| Moments::new(tile))
        .for_every_backbone(tile);
    // `struct_v2` last: its buffers push the tile out of the L2 cache.
    model
        .avx8
        .eval(tile, &moments, mode, shared, scratch, &mut vector[98..]);
    if let Some(turbo) = reuse_turbo {
        vector[33..98].copy_from_slice(&turbo[33..98]);
    } else {
        model
            .turbo
            .eval(tile, &moments, mode, scratch, &mut vector[33..98]);
    }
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
    mode: Mode,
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
        (mode == Mode::Fast)
            .then_some(model.joint_q13.as_ref())
            .flatten(),
        out.row_mut(slots),
    );
}

fn stem_ints_row(page: &Page, (x, y): (usize, usize), out: &mut [backbones::Facts]) {
    simd::stem_ints_row(&page.pixels, page.width, page.channels, x, y, out);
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
    fn seam_scan_only_flags_chroma_near_a_non_overlapping_seam() {
        let raw = page(512, 300, |_, _| [120; 3]);
        let mut quiet = Page::padded(&raw, 512, 300, 3).expect("page");
        assert!(!page_seam_exceeds(
            &quiet,
            STRIDE_FAST,
            SEAM_CHROMA_MIN as u8
        ));
        // A coloured pixel away from the x = 256 seam is ignored.
        quiet.pixels.to_mut()[100 * 512 * 3..][..3].copy_from_slice(&[250, 10, 10]);
        assert!(!page_seam_exceeds(
            &quiet,
            STRIDE_FAST,
            SEAM_CHROMA_MIN as u8
        ));
        // One inside the 16 px seam band triggers the overlapping re-check.
        quiet.pixels.to_mut()[(100 * 512 + 250) * 3..][..3].copy_from_slice(&[250, 10, 10]);
        assert!(page_seam_exceeds(
            &quiet,
            STRIDE_FAST,
            SEAM_CHROMA_MIN as u8
        ));
        let _ = &mut quiet;
    }

    #[test]
    fn reusing_identical_tile_vectors_preserves_features() {
        let model = arbitrary_model();
        let pixels = page(700, 300, |x, y| {
            [(x * 3 + y) as u8, (y * 5) as u8, (x ^ y) as u8]
        });
        let page = Page::padded(&pixels, 700, 300, 3).expect("page");
        let baseline = tile_vectors_config(&model, &page, STRIDE_FAST, Mode::Fast);
        let ys = tile_starts(page.height, STRIDE_FAST);
        let xs = tile_starts(page.width, STRIDE_FAST);
        let mut reuse = HashMap::new();
        for (iy, &y) in ys.iter().enumerate() {
            for (ix, &x) in xs.iter().enumerate() {
                reuse.insert((x, y), baseline[iy * xs.len() + ix]);
            }
        }
        let reused = tile_vectors_config_reuse_full(
            &model,
            &page,
            STRIDE_FAST,
            Mode::Fast,
            None,
            Some(&reuse),
            None,
        );
        assert_eq!(reused, baseline);
    }

    #[test]
    fn shared_blocks_match_tiles_reduced_on_their_own() {
        // Both sizes on the block grid and off it, and tiles moved back by less
        // than a full stride.
        let model = arbitrary_model();
        for (width, height) in [(301, 700), (304, 701), (564, 520), (768, 512)] {
            // One tile is solid, which matters where it shares no blocks.
            let pixels = page(width, height, |x, y| {
                if (256..512).contains(&x) && y < 256 {
                    return [90, 80, 70];
                }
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
                            stem_row(
                                &model,
                                &page,
                                (x, y + dy * BLOCK),
                                Mode::Fp32,
                                &mut tile,
                                slots,
                            );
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
