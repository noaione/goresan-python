//! Pillow's 8-bit resize (BOX / BILINEAR) and the colour conversions around it,
//! reproduced with the same fixed-point arithmetic so results match bit for bit.

use mangafilters::luma::luma;

use crate::simd::dispatch_kernel;

const PRECISION_BITS: u32 = 22;

#[derive(Clone, Copy)]
pub(crate) enum Filter {
    Box,
    Bilinear,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Box => 0.5,
            Filter::Bilinear => 1.0,
        }
    }

    fn eval(self, x: f64) -> f64 {
        match self {
            Filter::Box => {
                if x > -0.5 && x <= 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Filter::Bilinear => {
                let x = x.abs();
                if x < 1.0 { 1.0 - x } else { 0.0 }
            }
        }
    }
}

struct Coeffs {
    ksize: usize,
    /// (first source index, count) per output index
    bounds: Vec<(usize, usize)>,
    k: Vec<i32>,
}

fn precompute(in_size: usize, out_size: usize, filter: Filter) -> Coeffs {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let ss = 1.0 / filterscale;
    let mut bounds = Vec::with_capacity(out_size);
    let mut k = vec![0i32; out_size * ksize];
    let mut pre = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = (((center + support + 0.5) as i64).max(0) as usize).min(in_size) - xmin;
        let mut total = 0.0;
        for (x, p) in pre.iter_mut().enumerate().take(xmax) {
            let w = filter.eval(((x + xmin) as f64 - center + 0.5) * ss);
            *p = w;
            total += w;
        }
        let row = &mut k[xx * ksize..(xx + 1) * ksize];
        for x in 0..xmax {
            let w = if total != 0.0 { pre[x] / total } else { pre[x] };
            let scaled = w * (1u64 << PRECISION_BITS) as f64;
            row[x] = if w < 0.0 {
                (-0.5 + scaled) as i32
            } else {
                (0.5 + scaled) as i32
            };
        }
        bounds.push((xmin, xmax));
    }
    Coeffs { ksize, bounds, k }
}

#[inline]
fn clip8(ss: i32) -> u8 {
    (ss >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Horizontal pass over `rows` of `src`, producing only the output columns in `cols`.
fn horizontal(
    src: &[u8],
    sw: usize,
    c: usize,
    rows: std::ops::Range<usize>,
    h: Option<&Coeffs>,
    cols: &[usize],
) -> Vec<u8> {
    let nc = cols.len();
    let mut out = vec![0u8; rows.len() * nc * c];
    let Some(h) = h else {
        for (dst, r) in out.chunks_exact_mut(nc * c).zip(rows) {
            let row = &src[r * sw * c..(r + 1) * sw * c];
            for (d, &x) in dst.chunks_exact_mut(c).zip(cols) {
                d.copy_from_slice(&row[x * c..(x + 1) * c]);
            }
        }
        return out;
    };
    // per wanted column: first source sample and its taps, laid out tap-major so the
    // inner loop walks the columns with one weight vector per tap
    let taps = cols.iter().map(|&x| h.bounds[x].1).max().unwrap_or(0);
    let start: Vec<usize> = cols.iter().map(|&x| h.bounds[x].0).collect();
    let weights: Vec<i32> = (0..taps)
        .flat_map(|i| {
            cols.iter().map(move |&x| {
                if i < h.bounds[x].1 {
                    h.k[x * h.ksize + i]
                } else {
                    0
                }
            })
        })
        .collect();
    horizontal_pass(&mut out, src, sw, c, rows, &start, &weights);
    out
}

dispatch_kernel! {
    fn horizontal_pass(
        out: &mut [u8],
        src: &[u8],
        sw: usize,
        c: usize,
        rows: std::ops::Range<usize>,
        start: &[usize],
        weights: &[i32],
    ) {
        let nc = start.len();
        let mut acc = vec![0i32; nc];
        for (dst, r) in out.chunks_exact_mut(nc * c).zip(rows) {
            let row = &src[r * sw * c..(r + 1) * sw * c];
            for ch in 0..c {
                acc.fill(1i32 << (PRECISION_BITS - 1));
                for (i, wi) in weights.chunks_exact(nc).enumerate() {
                    for ((a, &x0), &w) in acc.iter_mut().zip(start).zip(wi) {
                        // zero-weight padding taps may point past the row: clamp the read
                        let px = row.get((x0 + i) * c + ch).copied().unwrap_or(0);
                        *a += px as i32 * w;
                    }
                }
                for (j, &a) in acc.iter().enumerate() {
                    dst[j * c + ch] = clip8(a);
                }
            }
        }
    }
}

dispatch_kernel! {
    // Vertical pass over `stride` interleaved values per row, starting at source row `first`.
    fn vertical(src: &[u8], stride: usize, first: usize, v: &Coeffs, oh: usize) -> Vec<u8> {
        let mut res = vec![0u8; oh * stride];
        let mut acc = vec![0i32; stride];
        for (y, dst) in res.chunks_exact_mut(stride).enumerate() {
            let (ymin, n) = v.bounds[y];
            acc.fill(1i32 << (PRECISION_BITS - 1));
            for (i, &w) in v.k[y * v.ksize..y * v.ksize + n].iter().enumerate() {
                let row = &src[(ymin + i - first) * stride..][..stride];
                for (a, &p) in acc.iter_mut().zip(row) {
                    *a += p as i32 * w;
                }
            }
            for (d, &a) in dst.iter_mut().zip(&acc) {
                *d = clip8(a);
            }
        }
        res
    }
}

/// A borrowed 8-bit image: `channels` interleaved values per pixel, row-major.
#[derive(Clone, Copy)]
pub(crate) struct Plane<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub channels: usize,
}

/// Resize `src` to `(ow, oh)` and return only the
/// output columns in `cols`, as a (oh x cols.len() x c) buffer.
///
/// Pass order follows Pillow 13: the vertical pass runs first when the height shrinks
/// by more than twice what the width does (intermediate rounding makes this observable).
pub(crate) fn resize(
    src: Plane<'_>,
    (ow, oh): (usize, usize),
    filter: Filter,
    cols: &[usize],
) -> Vec<u8> {
    let Plane {
        data: src,
        width: sw,
        height: sh,
        channels: c,
    } = src;
    let horiz = (ow != sw).then(|| precompute(sw, ow, filter));
    let vert = (oh != sh).then(|| precompute(sh, oh, filter));
    let vertical_first = sh > oh && (sh - oh) as i64 > (sw as i64 - ow as i64) * 2;

    let Some(v) = vert else {
        return horizontal(src, sw, c, 0..sh, horiz.as_ref(), cols);
    };
    if vertical_first {
        let tmp = vertical(src, sw * c, 0, &v, oh);
        return horizontal(&tmp, sw, c, 0..oh, horiz.as_ref(), cols);
    }
    let (b0, _) = v.bounds[0];
    let (bl, nl) = v.bounds[oh - 1];
    let tmp = horizontal(src, sw, c, b0..bl + nl, horiz.as_ref(), cols);
    vertical(&tmp, cols.len() * c, b0, &v, oh)
}

#[inline]
fn muldiv255(a: u32, b: u32) -> u32 {
    let t = a * b + 128;
    ((t >> 8) + t) >> 8
}

/// RGBA -> RGBa (premultiplied), as Pillow does before resizing RGBA images.
pub(crate) fn premultiply(rgba: &[u8]) -> Vec<u8> {
    let mut out = rgba.to_vec();
    for px in out.as_chunks_mut::<4>().0 {
        let a = px[3] as u32;
        for v in &mut px[..3] {
            *v = muldiv255(*v as u32, a) as u8;
        }
    }
    out
}

/// RGBa -> RGBA, in place.
pub(crate) fn unpremultiply(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = px[3] as u32;
        if a != 0 && a != 255 {
            for v in &mut px[..3] {
                *v = ((255 * *v as u32) / a).min(255) as u8;
            }
        }
    }
}

/// Pillow's `alpha_composite` over opaque white needs two coefficients that depend only on alpha.
fn white_coeffs() -> [(u32, u32); 256] {
    const P: u32 = 7;
    std::array::from_fn(|sa| {
        let sa = sa as u32;
        if sa == 0 {
            return (0, 255 << P);
        }
        let outa255 = sa * 255 + 255 * (255 - sa);
        let coef1 = sa * 255 * 255 * (1 << P) / outa255;
        (coef1, 255 * (1 << P) - coef1)
    })
}

/// An RGBA pixel composited over opaque white, as luma.
#[inline]
fn composite_white_luma(px: &[u8; 4], coeffs: &[(u32, u32); 256]) -> u8 {
    const P: u32 = 7;
    if px[3] == 0 {
        return 255;
    }
    let (coef1, coef2) = coeffs[px[3] as usize];
    let mix = |c: u8| {
        let t = c as u32 * coef1 + 255 * coef2 + (0x80 << P);
        (((t >> 8) + t) >> 8 >> P) as u8
    };
    luma(mix(px[0]), mix(px[1]), mix(px[2]))
}

/// The page as a BT.709 luma plane (composited onto white when it has alpha).
pub(crate) fn to_luma(data: &[u8], channels: crate::Channels) -> std::borrow::Cow<'_, [u8]> {
    use crate::Channels::*;
    match channels {
        Gray => data.into(),
        Rgb => data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| luma(p[0], p[1], p[2]))
            .collect::<Vec<_>>()
            .into(),
        Rgba => {
            let coeffs = white_coeffs();
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|p| composite_white_luma(p, &coeffs))
                .collect::<Vec<_>>()
                .into()
        }
    }
}
