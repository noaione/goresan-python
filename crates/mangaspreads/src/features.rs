use crate::image::{Channels, PageImage};
use crate::resample::{self, Filter, Plane};

/// Every page is compared at this height.
pub const WORK_H: usize = 1200;
/// Columns kept per side, column 0 = the edge itself.
pub const EDGE_BAND: usize = 8;

/// A (WORK_H x EDGE_BAND) float band, stored column by column.
#[derive(Clone, Debug, PartialEq)]
pub struct Band(pub(crate) Vec<f32>);

impl Band {
    pub(crate) fn zeros() -> Self {
        Band(vec![0.0; WORK_H * EDGE_BAND])
    }

    /// Column-major samples (`EDGE_BAND` columns of `WORK_H` rows), or `None` on a wrong length.
    pub fn from_vec(samples: Vec<f32>) -> Option<Self> {
        (samples.len() == WORK_H * EDGE_BAND).then_some(Band(samples))
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.0
    }

    #[inline]
    pub fn col(&self, c: usize) -> &[f32] {
        &self.0[c * WORK_H..(c + 1) * WORK_H]
    }

    #[inline]
    pub(crate) fn col_mut(&mut self, c: usize) -> &mut [f32] {
        &mut self.0[c * WORK_H..(c + 1) * WORK_H]
    }
}

/// Everything detection needs from one page, a few tens of KB instead of the image.
#[derive(Clone, Debug)]
pub struct EdgeFeatures {
    pub height: u32,
    pub width: u32,
    /// Column 0 = left edge.
    pub left: Band,
    /// Column 0 = right edge.
    pub right: Band,
    /// Brightness of blank paper on this page.
    pub paper: f64,
    /// A straight vertical panel frame runs along the inner left margin.
    pub left_has_panel_border: bool,
    /// A straight vertical panel frame runs along the inner right margin.
    pub right_has_panel_border: bool,
}

impl EdgeFeatures {
    pub fn portrait(&self) -> bool {
        self.width as f64 <= self.height as f64 * 1.05
    }
}

/// OpenCV's COLOR_RGB2GRAY in 15-bit fixed point.
#[inline]
fn gray(r: u8, g: u8, b: u8) -> f32 {
    ((r as i32 * 9798 + g as i32 * 19235 + b as i32 * 3735 + 16384) >> 15) as f32
}

/// Transparent areas are composited onto white, mirroring numpy's float32 arithmetic.
#[inline]
fn gray_rgba(px: &[u8]) -> f32 {
    let a = px[3] as f32 / 255.0f32;
    let mix = |c: u8| (c as f32 * a + 255.0f32 * (1.0f32 - a)) as u8;
    gray(mix(px[0]), mix(px[1]), mix(px[2]))
}

#[inline]
fn gray_px(channels: Channels, px: &[u8]) -> f32 {
    match channels {
        Channels::Gray => px[0] as f32,
        Channels::Rgb => gray(px[0], px[1], px[2]),
        Channels::Rgba => gray_rgba(px),
    }
}

fn percentile99(plane: &[u8]) -> f64 {
    // four interleaved histograms avoid store-to-load stalls on flat regions
    let mut hists = [[0usize; 256]; 4];
    let (quads, rest) = plane.as_chunks::<4>();
    for q in quads {
        for (h, &v) in hists.iter_mut().zip(q) {
            h[v as usize] += 1;
        }
    }
    for &v in rest {
        hists[0][v as usize] += 1;
    }
    let hist: [usize; 256] = std::array::from_fn(|i| hists.iter().map(|h| h[i]).sum());
    let nth = |k: usize| -> f64 {
        let mut seen = 0;
        for (v, &c) in hist.iter().enumerate() {
            seen += c;
            if seen > k {
                return v as f64;
            }
        }
        255.0
    };
    let virt = (plane.len() - 1) as f64 * (99.0 / 100.0);
    let prev = virt.floor();
    let t = virt - prev;
    let a = nth(prev as usize);
    let b = nth((prev as usize + 1).min(plane.len() - 1));
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

fn plane(data: &[u8], width: usize, height: usize, channels: usize) -> Plane<'_> {
    Plane {
        data,
        width,
        height,
        channels,
    }
}

/// Box-resize the page to `size`, keeping only `cols` of the output.
fn sample_cols(img: &PageImage<'_>, size: (usize, usize), cols: &[usize]) -> Vec<u8> {
    let (w, h) = (img.width as usize, img.height as usize);
    let c = img.channels.count();
    if img.channels == Channels::Rgba && size != (w, h) {
        let pre = resample::premultiply(img.data);
        let mut r = resample::resize(plane(&pre, w, h, c), size, Filter::Box, cols);
        resample::unpremultiply(&mut r);
        r
    } else {
        resample::resize(plane(img.data, w, h, c), size, Filter::Box, cols)
    }
}

/// Rows the inner margins are sampled at when looking for a panel frame.
const BORDER_H: usize = 300;

/// Look for a panel frame in the inner ~8% of each side. Framed single pages
/// with gray or gradient margins can otherwise match across the seam.
fn panel_borders(img: &PageImage<'_>, width: usize) -> (bool, bool) {
    if width < 4 * EDGE_BAND {
        return (false, false);
    }
    let bw = ((width as f64 * 0.08).round() as usize)
        .clamp(12, 72)
        .min(width / 2);
    let cols: Vec<usize> = (0..bw).chain(width - bw..width).collect();
    let small = sample_cols(img, (width, BORDER_H), &cols);
    let (c, nc) = (img.channels.count(), cols.len());
    // column-major, column 0 = the page edge
    let mut left = vec![0.0f32; bw * BORDER_H];
    let mut right = vec![0.0f32; bw * BORDER_H];
    for y in 0..BORDER_H {
        let at = |j: usize| gray_px(img.channels, &small[(y * nc + j) * c..(y * nc + j + 1) * c]);
        for j in 0..bw {
            left[j * BORDER_H + y] = at(j);
            right[j * BORDER_H + y] = at(nc - 1 - j);
        }
    }
    (
        has_panel_frame(&left, bw, BORDER_H),
        has_panel_frame(&right, bw, BORDER_H),
    )
}

fn has_panel_frame(grid: &[f32], bw: usize, h: usize) -> bool {
    let col = |c: usize| &grid[c * h..(c + 1) * h];
    let rows = h / 20..h - h / 20;
    let active = rows.len();
    for c in 3..bw {
        let (cur, prev) = (col(c), col(c - 2));
        let (mut dark_steps, mut steps) = (0usize, 0usize);
        for y in rows.clone() {
            let diff = prev[y] - cur[y];
            dark_steps += usize::from(cur[y] < 100.0 && diff >= 40.0);
            steps += usize::from(diff.abs() >= 40.0);
        }
        let gutter = c - 2;
        // a light or halftone gutter bounded by a crisp dark stroke
        if dark_steps * 100 >= active * 50 {
            let dark: usize = (0..gutter)
                .map(|g| col(g)[rows.clone()].iter().filter(|&&v| v < 100.0).count())
                .sum();
            if dark * 100 < gutter * active * 8 {
                return true;
            }
        }
        // a stroke of either polarity behind a horizontally flat gutter of 4+ columns
        if c >= 6 && steps * 100 >= active * 50 {
            let flat = rows
                .clone()
                .filter(|&y| {
                    let (lo, hi) =
                        (0..gutter).fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), g| {
                            let v = grid[g * h + y];
                            (lo.min(v), hi.max(v))
                        });
                    hi - lo < 25.0
                })
                .count();
            if flat * 100 >= active * 88 {
                return true;
            }
        }
    }
    false
}

pub fn edge_features(img: &PageImage<'_>) -> EdgeFeatures {
    let (w, h) = (img.width as usize, img.height as usize);
    let width = ((w * WORK_H) as f64 / h as f64)
        .round_ties_even()
        .max((2 * EDGE_BAND) as f64) as usize;
    let cols: Vec<usize> = (0..EDGE_BAND).chain(width - EDGE_BAND..width).collect();
    let c = img.channels.count();
    let small = sample_cols(img, (width, WORK_H), &cols);

    let nc = cols.len();
    let mut left = Band::zeros();
    let mut right = Band::zeros();
    for row in 0..WORK_H {
        for j in 0..nc {
            let g = gray_px(
                img.channels,
                &small[(row * nc + j) * c..(row * nc + j + 1) * c],
            );
            if j < EDGE_BAND {
                left.col_mut(j)[row] = g;
            } else {
                right.col_mut(nc - 1 - j)[row] = g;
            }
        }
    }

    let luma = resample::to_luma(img.data, img.channels);
    let all: Vec<usize> = (0..width).collect();
    let plane = resample::resize(
        plane(&luma, w, h, 1),
        (width, WORK_H),
        Filter::Bilinear,
        &all,
    );
    let (left_has_panel_border, right_has_panel_border) = panel_borders(img, width);
    EdgeFeatures {
        height: img.height,
        width: img.width,
        left,
        right,
        paper: percentile99(&plane),
        left_has_panel_border,
        right_has_panel_border,
    }
}
