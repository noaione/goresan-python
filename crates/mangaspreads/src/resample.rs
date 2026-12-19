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

/// Source column spans required to compute `cols` under optional horizontal coefficients.
fn source_spans(cols: &[usize], horiz: Option<&Coeffs>) -> Vec<std::ops::Range<usize>> {
    let mut spans: Vec<std::ops::Range<usize>> = cols
        .iter()
        .filter_map(|&x| match horiz {
            Some(h) => {
                let (xmin, xmax) = h.bounds[x];
                (xmax > 0).then_some(xmin..xmin + xmax)
            }
            None => Some(x..x + 1),
        })
        .collect();
    if spans.is_empty() {
        return spans;
    }
    spans.sort_unstable_by_key(|r| (r.start, r.end));
    let mut merged: Vec<std::ops::Range<usize>> = Vec::with_capacity(spans.len());
    for span in spans {
        if let Some(last) = merged.last_mut()
            && span.start <= last.end
        {
            last.end = last.end.max(span.end);
            continue;
        }
        merged.push(span);
    }
    merged
}

fn span_offsets(spans: &[std::ops::Range<usize>]) -> (Vec<usize>, usize) {
    let mut offsets = Vec::with_capacity(spans.len());
    let mut total = 0;
    for span in spans {
        offsets.push(total);
        total += span.len();
    }
    (offsets, total)
}

#[inline]
fn remap_index(x: usize, spans: &[std::ops::Range<usize>], offsets: &[usize]) -> usize {
    let idx = spans.partition_point(|s| s.start <= x) - 1;
    offsets[idx] + (x - spans[idx].start)
}

fn pack_bounds(cols: &[usize], horiz: &Coeffs) -> (Vec<(usize, usize)>, Vec<i32>) {
    let mut bounds = Vec::with_capacity(cols.len());
    let total_taps: usize = cols.iter().map(|&x| horiz.bounds[x].1).sum();
    let mut weights = Vec::with_capacity(total_taps);
    for &x in cols {
        let (xmin, xmax) = horiz.bounds[x];
        bounds.push((xmin, xmax));
        weights.extend_from_slice(&horiz.k[x * horiz.ksize..x * horiz.ksize + xmax]);
    }
    (bounds, weights)
}

fn remap_bounds(
    cols: &[usize],
    horiz: &Coeffs,
    spans: &[std::ops::Range<usize>],
    offsets: &[usize],
) -> (Vec<(usize, usize)>, Vec<i32>) {
    let mut bounds = Vec::with_capacity(cols.len());
    let total_taps: usize = cols.iter().map(|&x| horiz.bounds[x].1).sum();
    let mut weights = Vec::with_capacity(total_taps);
    for &x in cols {
        let (xmin, xmax) = horiz.bounds[x];
        let packed = if xmax > 0 {
            remap_index(xmin, spans, offsets)
        } else {
            0
        };
        bounds.push((packed, xmax));
        weights.extend_from_slice(&horiz.k[x * horiz.ksize..x * horiz.ksize + xmax]);
    }
    (bounds, weights)
}

fn remap_cols(cols: &[usize], spans: &[std::ops::Range<usize>], offsets: &[usize]) -> Vec<usize> {
    cols.iter()
        .map(|&x| remap_index(x, spans, offsets))
        .collect()
}

fn vert_row_range(v: &Coeffs, oh: usize) -> std::ops::Range<usize> {
    let mut start = usize::MAX;
    let mut end = 0usize;
    for &(ymin, n) in &v.bounds[..oh] {
        if n > 0 {
            start = start.min(ymin);
            end = end.max(ymin + n);
        }
    }
    if start == usize::MAX {
        0..0
    } else {
        start..end
    }
}

/// Horizontal pass over `rows` of `src`, producing only the output columns specified by
/// `packed_cols` or `(bounds, weights)`.
fn horizontal_with_packed(
    out: &mut [u8],
    src: &[u8],
    sw: usize,
    c: usize,
    rows: std::ops::Range<usize>,
    bounds: &[(usize, usize)],
    weights: &[i32],
) {
    let nc = bounds.len();
    assert_eq!(out.len(), rows.len() * nc * c);
    assert!(
        bounds
            .iter()
            .all(|&(xmin, xmax)| xmin.checked_add(xmax).is_some_and(|end| end <= sw))
    );
    let total_taps: usize = bounds.iter().map(|&(_, xmax)| xmax).sum();
    assert_eq!(weights.len(), total_taps);

    match c {
        1 => horizontal_pass_1(out, src, sw, rows, bounds, weights),
        3 => horizontal_pass_3(out, src, sw, rows, bounds, weights),
        4 => horizontal_pass_4(out, src, sw, rows, bounds, weights),
        _ => horizontal_pass_n(out, src, sw, c, rows, bounds, weights),
    }
}

fn horizontal_copy(
    out: &mut [u8],
    src: &[u8],
    sw: usize,
    c: usize,
    rows: std::ops::Range<usize>,
    cols: &[usize],
) {
    let nc = cols.len();
    for (dst, r) in out.chunks_exact_mut(nc * c).zip(rows) {
        let row = &src[r * sw * c..(r + 1) * sw * c];
        for (d, &x) in dst.chunks_exact_mut(c).zip(cols) {
            d.copy_from_slice(&row[x * c..(x + 1) * c]);
        }
    }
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
        horizontal_copy(&mut out, src, sw, c, rows, cols);
        return out;
    };
    let (bounds, weights) = pack_bounds(cols, h);
    horizontal_with_packed(&mut out, src, sw, c, rows, &bounds, &weights);
    out
}

dispatch_kernel! {
    fn horizontal_pass_1(
        out: &mut [u8],
        src: &[u8],
        sw: usize,
        rows: std::ops::Range<usize>,
        bounds: &[(usize, usize)],
        weights: &[i32],
    ) {
        let nc = bounds.len();
        let bias = 1i32 << (PRECISION_BITS - 1);
        let mut dst_rows = out.chunks_exact_mut(nc);
        let mut r = rows.start;

        while r + 4 <= rows.end {
            let r0 = &src[r * sw..(r + 1) * sw];
            let r1 = &src[(r + 1) * sw..(r + 2) * sw];
            let r2 = &src[(r + 2) * sw..(r + 3) * sw];
            let r3 = &src[(r + 3) * sw..(r + 4) * sw];
            let d0 = dst_rows.next().unwrap();
            let d1 = dst_rows.next().unwrap();
            let d2 = dst_rows.next().unwrap();
            let d3 = dst_rows.next().unwrap();
            let mut w_off = 0;
            for (j, &(xmin, xmax)) in bounds.iter().enumerate() {
                let end = xmin + xmax;
                let wi = &weights[w_off..w_off + xmax];
                w_off += xmax;
                let (mut a0, mut a1, mut a2, mut a3) = (bias, bias, bias, bias);
                for ((((&s0, &s1), &s2), &s3), &w) in r0[xmin..end]
                    .iter()
                    .zip(&r1[xmin..end])
                    .zip(&r2[xmin..end])
                    .zip(&r3[xmin..end])
                    .zip(wi)
                {
                    a0 += s0 as i32 * w;
                    a1 += s1 as i32 * w;
                    a2 += s2 as i32 * w;
                    a3 += s3 as i32 * w;
                }
                d0[j] = clip8(a0);
                d1[j] = clip8(a1);
                d2[j] = clip8(a2);
                d3[j] = clip8(a3);
            }
            r += 4;
        }

        while r < rows.end {
            let row = &src[r * sw..(r + 1) * sw];
            let dst = dst_rows.next().unwrap();
            let mut w_off = 0;
            for (d, &(xmin, xmax)) in dst.iter_mut().zip(bounds) {
                let wi = &weights[w_off..w_off + xmax];
                w_off += xmax;
                let mut acc = bias;
                for (&s, &w) in row[xmin..xmin + xmax].iter().zip(wi) {
                    acc += s as i32 * w;
                }
                *d = clip8(acc);
            }
            r += 1;
        }
    }
}

dispatch_kernel! {
    fn horizontal_pass_3(
        out: &mut [u8],
        src: &[u8],
        sw: usize,
        rows: std::ops::Range<usize>,
        bounds: &[(usize, usize)],
        weights: &[i32],
    ) {
        let nc = bounds.len();
        let bias = 1i32 << (PRECISION_BITS - 1);
        for (dst, r) in out.chunks_exact_mut(nc * 3).zip(rows) {
            let row = &src[r * sw * 3..(r + 1) * sw * 3];
            let mut w_off = 0;
            for (d, &(xmin, xmax)) in dst.as_chunks_mut::<3>().0.iter_mut().zip(bounds) {
                let wi = &weights[w_off..w_off + xmax];
                w_off += xmax;
                let mut acc = [bias; 3];
                for (px, &w) in row[xmin * 3..(xmin + xmax) * 3]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(wi)
                {
                    acc[0] += px[0] as i32 * w;
                    acc[1] += px[1] as i32 * w;
                    acc[2] += px[2] as i32 * w;
                }
                *d = [clip8(acc[0]), clip8(acc[1]), clip8(acc[2])];
            }
        }
    }
}

dispatch_kernel! {
    fn horizontal_pass_4(
        out: &mut [u8],
        src: &[u8],
        sw: usize,
        rows: std::ops::Range<usize>,
        bounds: &[(usize, usize)],
        weights: &[i32],
    ) {
        let nc = bounds.len();
        let bias = 1i32 << (PRECISION_BITS - 1);
        for (dst, r) in out.chunks_exact_mut(nc * 4).zip(rows) {
            let row = &src[r * sw * 4..(r + 1) * sw * 4];
            let mut w_off = 0;
            for (d, &(xmin, xmax)) in dst.as_chunks_mut::<4>().0.iter_mut().zip(bounds) {
                let wi = &weights[w_off..w_off + xmax];
                w_off += xmax;
                let mut acc = [bias; 4];
                for (px, &w) in row[xmin * 4..(xmin + xmax) * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(wi)
                {
                    acc[0] += px[0] as i32 * w;
                    acc[1] += px[1] as i32 * w;
                    acc[2] += px[2] as i32 * w;
                    acc[3] += px[3] as i32 * w;
                }
                *d = [clip8(acc[0]), clip8(acc[1]), clip8(acc[2]), clip8(acc[3])];
            }
        }
    }
}

dispatch_kernel! {
    fn horizontal_pass_n(
        out: &mut [u8],
        src: &[u8],
        sw: usize,
        c: usize,
        rows: std::ops::Range<usize>,
        bounds: &[(usize, usize)],
        weights: &[i32],
    ) {
        let nc = bounds.len();
        let bias = 1i32 << (PRECISION_BITS - 1);
        let mut acc = vec![0i32; c];
        for (dst, r) in out.chunks_exact_mut(nc * c).zip(rows) {
            let row = &src[r * sw * c..(r + 1) * sw * c];
            let mut w_off = 0;
            for (d, &(xmin, xmax)) in dst.chunks_exact_mut(c).zip(bounds) {
                let wi = &weights[w_off..w_off + xmax];
                w_off += xmax;
                acc.fill(bias);
                for (px, &w) in row[xmin * c..(xmin + xmax) * c].chunks_exact(c).zip(wi) {
                    for (a, &p) in acc.iter_mut().zip(px) {
                        *a += p as i32 * w;
                    }
                }
                for (dv, &a) in d.iter_mut().zip(&acc) {
                    *dv = clip8(a);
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

dispatch_kernel! {
    // Vertical pass over only the source columns in `spans`, packing them contiguously.
    fn vertical_spans(
        src: &[u8],
        sw: usize,
        c: usize,
        first: usize,
        v: &Coeffs,
        oh: usize,
        spans: &[std::ops::Range<usize>],
        needed: usize,
    ) -> Vec<u8> {
        let out_stride = needed * c;
        let src_stride = sw * c;
        let mut res = vec![0u8; oh * out_stride];
        let mut acc = vec![0i32; out_stride];
        for (y, dst) in res.chunks_exact_mut(out_stride).enumerate() {
            let (ymin, n) = v.bounds[y];
            acc.fill(1i32 << (PRECISION_BITS - 1));
            for (i, &w) in v.k[y * v.ksize..y * v.ksize + n].iter().enumerate() {
                let row = &src[(ymin + i - first) * src_stride..][..src_stride];
                let mut offset = 0;
                for span in spans {
                    let bytes = span.len() * c;
                    let sub = &row[span.start * c..span.end * c];
                    for (a, &p) in acc[offset..offset + bytes].iter_mut().zip(sub) {
                        *a += p as i32 * w;
                    }
                    offset += bytes;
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

/// Resize `src` to `(ow, oh)` and return only the output columns in `cols`,
/// as a (oh x cols.len() x c) buffer. When `premultiply_rgba` is true and the
/// image is 4-channel and resized, only the needed source region is premultiplied
/// before resizing and the output is unpremultiplied afterwards.
///
/// Pass order follows Pillow 13: the vertical pass runs first when the height shrinks
/// by more than twice what the width does (intermediate rounding makes this observable).
pub(crate) fn resize_cols(
    src: Plane<'_>,
    (ow, oh): (usize, usize),
    filter: Filter,
    cols: &[usize],
    premultiply_rgba: bool,
) -> Vec<u8> {
    if cols.is_empty() {
        return Vec::new();
    }
    let Plane {
        data: src,
        width: sw,
        height: sh,
        channels: c,
    } = src;
    let horiz = (ow != sw).then(|| precompute(sw, ow, filter));
    let vert = (oh != sh).then(|| precompute(sh, oh, filter));
    // Must use the original image dimensions, never the packed span width.
    let vertical_first = sh > oh && (sh - oh) as i64 > (sw as i64 - ow as i64) * 2;

    if premultiply_rgba && c == 4 && (ow, oh) != (sw, sh) {
        let spans = source_spans(cols, horiz.as_ref());
        let (offsets, needed) = span_offsets(&spans);
        let row_range = vert.as_ref().map_or(0..sh, |v| vert_row_range(v, oh));
        let compact = premultiply_spans(src, sw, row_range.clone(), &spans, needed);
        let mut out = if let Some(v) = vert.as_ref() {
            if vertical_first {
                let tmp = vertical(&compact, needed * 4, row_range.start, v, oh);
                horizontal_remapped(&tmp, needed, 4, 0..oh, horiz.as_ref(), cols, &spans, &offsets)
            } else {
                let tmp = horizontal_remapped(
                    &compact,
                    needed,
                    4,
                    0..row_range.len(),
                    horiz.as_ref(),
                    cols,
                    &spans,
                    &offsets,
                );
                vertical(&tmp, cols.len() * 4, row_range.start, v, oh)
            }
        } else {
            horizontal_remapped(
                &compact,
                needed,
                4,
                0..row_range.len(),
                horiz.as_ref(),
                cols,
                &spans,
                &offsets,
            )
        };
        unpremultiply(&mut out);
        return out;
    }

    let Some(v) = vert else {
        return horizontal(src, sw, c, 0..sh, horiz.as_ref(), cols);
    };
    if vertical_first {
        let spans = source_spans(cols, horiz.as_ref());
        let (offsets, needed) = span_offsets(&spans);
        if needed < sw {
            let tmp = vertical_spans(src, sw, c, 0, &v, oh, &spans, needed);
            return horizontal_remapped(&tmp, needed, c, 0..oh, horiz.as_ref(), cols, &spans, &offsets);
        }
        let tmp = vertical(src, sw * c, 0, &v, oh);
        return horizontal(&tmp, sw, c, 0..oh, horiz.as_ref(), cols);
    }
    let row_range = vert_row_range(&v, oh);
    let tmp = horizontal(src, sw, c, row_range.clone(), horiz.as_ref(), cols);
    vertical(&tmp, cols.len() * c, row_range.start, &v, oh)
}

#[allow(clippy::too_many_arguments)]
fn horizontal_remapped(
    src: &[u8],
    sw: usize,
    c: usize,
    rows: std::ops::Range<usize>,
    horiz: Option<&Coeffs>,
    cols: &[usize],
    spans: &[std::ops::Range<usize>],
    offsets: &[usize],
) -> Vec<u8> {
    let nc = cols.len();
    let mut out = vec![0u8; rows.len() * nc * c];
    match horiz {
        Some(h) => {
            let (bounds, weights) = remap_bounds(cols, h, spans, offsets);
            horizontal_with_packed(&mut out, src, sw, c, rows, &bounds, &weights);
        }
        None => {
            let packed_cols = remap_cols(cols, spans, offsets);
            horizontal_copy(&mut out, src, sw, c, rows, &packed_cols);
        }
    }
    out
}

#[inline]
fn muldiv255(a: u32, b: u32) -> u32 {
    let t = a * b + 128;
    ((t >> 8) + t) >> 8
}

/// Pack and premultiply only the RGBA pixels inside `rows × spans`.
fn premultiply_spans(
    rgba: &[u8],
    sw: usize,
    rows: std::ops::Range<usize>,
    spans: &[std::ops::Range<usize>],
    needed: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; rows.len() * needed * 4];
    for (dst_row, r) in out.chunks_exact_mut(needed * 4).zip(rows) {
        let src_row = &rgba[r * sw * 4..(r + 1) * sw * 4];
        let mut offset = 0;
        for span in spans {
            let bytes = span.len() * 4;
            let dst = &mut dst_row[offset..offset + bytes];
            let src = &src_row[span.start * 4..span.end * 4];
            for (d, s) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<4>().0) {
                let a = s[3] as u32;
                *d = [
                    muldiv255(s[0] as u32, a) as u8,
                    muldiv255(s[1] as u32, a) as u8,
                    muldiv255(s[2] as u32, a) as u8,
                    s[3],
                ];
            }
            offset += bytes;
        }
    }
    out
}

/// RGBa -> RGBA, in place.
fn unpremultiply(rgba: &mut [u8]) {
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
