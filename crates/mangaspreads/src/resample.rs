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
        src: Plane<'_>,
        first: usize,
        v: &Coeffs,
        oh: usize,
        spans: &[std::ops::Range<usize>],
        needed: usize,
    ) -> Vec<u8> {
        let c = src.channels;
        let out_stride = needed * c;
        let src_stride = src.width * c;
        let mut res = vec![0u8; oh * out_stride];
        let mut acc = vec![0i32; out_stride];
        for (y, dst) in res.chunks_exact_mut(out_stride).enumerate() {
            let (ymin, n) = v.bounds[y];
            acc.fill(1i32 << (PRECISION_BITS - 1));
            for (i, &w) in v.k[y * v.ksize..y * v.ksize + n].iter().enumerate() {
                let row = &src.data[(ymin + i - first) * src_stride..][..src_stride];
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
                horizontal_remapped(
                    &tmp,
                    needed,
                    4,
                    0..oh,
                    horiz.as_ref(),
                    cols,
                    &spans,
                    &offsets,
                )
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
            let tmp = vertical_spans(
                Plane {
                    data: src,
                    width: sw,
                    height: sh,
                    channels: c,
                },
                0,
                &v,
                oh,
                &spans,
                needed,
            );
            return horizontal_remapped(
                &tmp,
                needed,
                c,
                0..oh,
                horiz.as_ref(),
                cols,
                &spans,
                &offsets,
            );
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
            for (d, s) in dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<4>().0)
            {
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
const WHITE_COEFFS: [(u32, u32); 256] = {
    const P: u32 = 7;
    let mut table = [(0u32, 0u32); 256];
    let mut i = 0usize;
    while i < 256 {
        let sa = i as u32;
        if sa == 0 {
            table[i] = (0, 255 << P);
        } else {
            let outa255 = sa * 255 + 255 * (255 - sa);
            let coef1 = sa * 255 * 255 * (1 << P) / outa255;
            table[i] = (coef1, 255 * (1 << P) - coef1);
        }
        i += 1;
    }
    table
};

/// An RGBA pixel composited over opaque white, as luma.
#[inline]
fn composite_white_luma(px: &[u8; 4]) -> u8 {
    const P: u32 = 7;
    if px[3] == 0 {
        return 255;
    }
    let (coef1, coef2) = WHITE_COEFFS[px[3] as usize];
    let mix = |c: u8| {
        let t = c as u32 * coef1 + 255 * coef2 + (0x80 << P);
        (((t >> 8) + t) >> 8 >> P) as u8
    };
    luma(mix(px[0]), mix(px[1]), mix(px[2]))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
unsafe fn luma_neon_16(
    r: std::arch::aarch64::uint8x16_t,
    g: std::arch::aarch64::uint8x16_t,
    b: std::arch::aarch64::uint8x16_t,
) -> std::arch::aarch64::uint8x16_t {
    use std::arch::aarch64::*;
    const RED: u16 = 13_933;
    const GREEN: u16 = 46_871;
    const BLUE: u16 = 4_732;
    const ROUND: u32 = 32_768;

    // SAFETY: pure NEON register arithmetic, no memory access.
    unsafe {
        let w_r = vdup_n_u16(RED);
        let w_g = vdup_n_u16(GREEN);
        let w_b = vdup_n_u16(BLUE);
        let w_rq = vdupq_n_u16(RED);
        let w_gq = vdupq_n_u16(GREEN);
        let w_bq = vdupq_n_u16(BLUE);
        let round = vdupq_n_u32(ROUND);

        let r0 = vmovl_u8(vget_low_u8(r));
        let g0 = vmovl_u8(vget_low_u8(g));
        let b0 = vmovl_u8(vget_low_u8(b));
        let s00 = vmlal_u16(
            vmlal_u16(
                vmlal_u16(round, vget_low_u16(r0), w_r),
                vget_low_u16(g0),
                w_g,
            ),
            vget_low_u16(b0),
            w_b,
        );
        let s01 = vmlal_high_u16(
            vmlal_high_u16(vmlal_high_u16(round, r0, w_rq), g0, w_gq),
            b0,
            w_bq,
        );
        let out0 = vcombine_u16(vshrn_n_u32::<16>(s00), vshrn_n_u32::<16>(s01));

        let r1 = vmovl_high_u8(r);
        let g1 = vmovl_high_u8(g);
        let b1 = vmovl_high_u8(b);
        let s10 = vmlal_u16(
            vmlal_u16(
                vmlal_u16(round, vget_low_u16(r1), w_r),
                vget_low_u16(g1),
                w_g,
            ),
            vget_low_u16(b1),
            w_b,
        );
        let s11 = vmlal_high_u16(
            vmlal_high_u16(vmlal_high_u16(round, r1, w_rq), g1, w_gq),
            b1,
            w_bq,
        );
        let out1 = vcombine_u16(vshrn_n_u32::<16>(s10), vshrn_n_u32::<16>(s11));

        vmovn_high_u16(vmovn_u16(out0), out1)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn rgb_to_luma_neon(src: &[u8], dst: &mut [u8]) {
    use std::arch::aarch64::{vld3q_u8, vst1q_u8};

    let pixels = dst.len();
    assert!(src.len() >= pixels * 3);
    let mut i = 0;
    // SAFETY: `i + 16 <= pixels` guarantees 48 bytes in `src` and 16 in `dst`.
    unsafe {
        while i + 16 <= pixels {
            let rgb = vld3q_u8(src.as_ptr().add(i * 3));
            vst1q_u8(dst.as_mut_ptr().add(i), luma_neon_16(rgb.0, rgb.1, rgb.2));
            i += 16;
        }
    }
    for (d, p) in dst[i..]
        .iter_mut()
        .zip(src[i * 3..pixels * 3].as_chunks::<3>().0)
    {
        *d = luma(p[0], p[1], p[2]);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn rgba_to_luma_neon(src: &[u8], dst: &mut [u8]) {
    use std::arch::aarch64::{vld4q_u8, vminvq_u8, vst1q_u8};

    let pixels = dst.len();
    assert!(src.len() >= pixels * 4);
    let mut i = 0;
    // SAFETY: `i + 16 <= pixels` guarantees 64 bytes in `src` and 16 in `dst`.
    unsafe {
        while i + 16 <= pixels {
            let rgba = vld4q_u8(src.as_ptr().add(i * 4));
            if vminvq_u8(rgba.3) == 255 {
                vst1q_u8(
                    dst.as_mut_ptr().add(i),
                    luma_neon_16(rgba.0, rgba.1, rgba.2),
                );
            } else {
                for (d, p) in dst[i..i + 16]
                    .iter_mut()
                    .zip(src[i * 4..(i + 16) * 4].as_chunks::<4>().0)
                {
                    *d = composite_white_luma(p);
                }
            }
            i += 16;
        }
    }
    for (d, p) in dst[i..]
        .iter_mut()
        .zip(src[i * 4..pixels * 4].as_chunks::<4>().0)
    {
        *d = composite_white_luma(p);
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
dispatch_kernel! {
    fn rgb_to_luma_generic(src: &[u8], dst: &mut [u8]) {
        for (d, p) in dst.iter_mut().zip(src.as_chunks::<3>().0) {
            *d = luma(p[0], p[1], p[2]);
        }
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
dispatch_kernel! {
    fn rgba_to_luma_generic(src: &[u8], dst: &mut [u8]) {
        let (chunks, tail) = src.as_chunks::<4>().0.as_chunks::<16>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<16>();
        for (dc, sc) in dst_chunks.iter_mut().zip(chunks) {
            if sc.iter().all(|p| p[3] == 255) {
                for (d, p) in dc.iter_mut().zip(sc) {
                    *d = luma(p[0], p[1], p[2]);
                }
            } else {
                for (d, p) in dc.iter_mut().zip(sc) {
                    *d = composite_white_luma(p);
                }
            }
        }
        for (d, p) in dst_tail.iter_mut().zip(tail) {
            *d = composite_white_luma(p);
        }
    }
}

/// Convert `dst.len()` pixels from `src` to BT.709 luma (compositing RGBA over white).
fn to_luma_slice(src: &[u8], channels: crate::Channels, dst: &mut [u8]) {
    use crate::Channels::*;
    match channels {
        Gray => dst.copy_from_slice(&src[..dst.len()]),
        Rgb => {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            // SAFETY: NEON is enabled on this target.
            unsafe {
                rgb_to_luma_neon(src, dst);
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            rgb_to_luma_generic(src, dst);
        }
        Rgba => {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            // SAFETY: NEON is enabled on this target.
            unsafe {
                rgba_to_luma_neon(src, dst);
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            rgba_to_luma_generic(src, dst);
        }
    }
}

/// The page as a BT.709 luma plane (composited onto white when it has alpha).
fn to_luma(data: &[u8], channels: crate::Channels) -> std::borrow::Cow<'_, [u8]> {
    if channels == crate::Channels::Gray {
        return data.into();
    }
    let pixels = data.len() / channels.count();
    let mut out = vec![0u8; pixels];
    to_luma_slice(data, channels, &mut out);
    out.into()
}

/// Accumulate a row into four interleaved histograms to avoid store-to-load stalls.
#[inline]
fn count_row(row: &[u8], hists: &mut [[usize; 256]; 4]) {
    let (quads, rest) = row.as_chunks::<4>();
    for q in quads {
        for (h, &v) in hists.iter_mut().zip(q) {
            h[v as usize] += 1;
        }
    }
    for &v in rest {
        hists[0][v as usize] += 1;
    }
}

dispatch_kernel! {
    fn vertical_row(
        src: &[u8],
        ow: usize,
        first: usize,
        ymin: usize,
        weights: &[i32],
        acc: &mut [i32],
        out: &mut [u8],
    ) {
        acc.fill(1i32 << (PRECISION_BITS - 1));
        for (i, &w) in weights.iter().enumerate() {
            let row = &src[(ymin + i - first) * ow..][..ow];
            for (a, &p) in acc.iter_mut().zip(row) {
                *a += p as i32 * w;
            }
        }
        for (d, &a) in out.iter_mut().zip(&*acc) {
            *d = clip8(a);
        }
    }
}

/// Resize the page's BT.709 luma plane to `(ow, oh)` with Pillow's bilinear filter
/// and return its 256-bin histogram without materializing the full resized plane.
pub(crate) fn luma_bilinear_histogram(
    data: &[u8],
    w: usize,
    h: usize,
    channels: crate::Channels,
    (ow, oh): (usize, usize),
) -> [usize; 256] {
    const STRIP: usize = 32;
    let c = channels.count();
    let horiz = (ow != w).then(|| precompute(w, ow, Filter::Bilinear));
    let vert = (oh != h).then(|| precompute(h, oh, Filter::Bilinear));
    let vertical_first = h > oh && (h - oh) as i64 > (w as i64 - ow as i64) * 2;
    let packed_h = horiz.as_ref().map(|co| {
        let all: Vec<usize> = (0..ow).collect();
        pack_bounds(&all, co)
    });

    let mut hists = [[0usize; 256]; 4];

    // Case A: no vertical resize.
    let Some(v) = vert else {
        if let Some((bounds, weights)) = packed_h.as_ref() {
            let mut luma_buf = if channels == crate::Channels::Gray {
                Vec::new()
            } else {
                vec![0u8; STRIP.min(h) * w]
            };
            let mut h_buf = vec![0u8; STRIP.min(h) * ow];
            for r0 in (0..h).step_by(STRIP) {
                let rows = STRIP.min(h - r0);
                let dst = &mut h_buf[..rows * ow];
                if channels == crate::Channels::Gray {
                    horizontal_pass_1(dst, data, w, r0..r0 + rows, bounds, weights);
                } else {
                    let luma_dst = &mut luma_buf[..rows * w];
                    to_luma_slice(&data[r0 * w * c..(r0 + rows) * w * c], channels, luma_dst);
                    horizontal_pass_1(dst, luma_dst, w, 0..rows, bounds, weights);
                }
                for row in dst.chunks_exact(ow) {
                    count_row(row, &mut hists);
                }
            }
        } else if channels == crate::Channels::Gray {
            count_row(data, &mut hists);
        } else {
            let mut luma_buf = vec![0u8; STRIP.min(h) * w];
            for r0 in (0..h).step_by(STRIP) {
                let rows = STRIP.min(h - r0);
                let luma_dst = &mut luma_buf[..rows * w];
                to_luma_slice(&data[r0 * w * c..(r0 + rows) * w * c], channels, luma_dst);
                for row in luma_dst.chunks_exact(w) {
                    count_row(row, &mut hists);
                }
            }
        }
        return std::array::from_fn(|i| hists.iter().map(|hist| hist[i]).sum());
    };

    // Case C: vertical pass first.
    if vertical_first {
        let luma = to_luma(data, channels);
        let mut h_buf = vec![0u8; STRIP.min(oh) * ow];
        let mut v_buf = vec![0u8; STRIP.min(oh) * w];
        let mut acc = vec![0i32; w];
        for y0 in (0..oh).step_by(STRIP) {
            let rows = STRIP.min(oh - y0);
            let v_dst = &mut v_buf[..rows * w];
            for (dy, dst) in v_dst.chunks_exact_mut(w).enumerate() {
                let y = y0 + dy;
                let (ymin, n) = v.bounds[y];
                let wi = &v.k[y * v.ksize..y * v.ksize + n];
                vertical_row(&luma, w, 0, ymin, wi, &mut acc, dst);
            }
            if let Some((bounds, weights)) = packed_h.as_ref() {
                let dst = &mut h_buf[..rows * ow];
                horizontal_pass_1(dst, v_dst, w, 0..rows, bounds, weights);
                for row in dst.chunks_exact(ow) {
                    count_row(row, &mut hists);
                }
            } else {
                for row in v_dst.chunks_exact(w) {
                    count_row(row, &mut hists);
                }
            }
        }
        return std::array::from_fn(|i| hists.iter().map(|hist| hist[i]).sum());
    }

    // Case B: horizontal pass first with a sliding cache of filtered rows.
    let mut max_src_rows = 0usize;
    for y0 in (0..oh).step_by(STRIP) {
        let y1 = (y0 + STRIP).min(oh);
        let mut rs = usize::MAX;
        let mut re = 0usize;
        for &(ymin, n) in &v.bounds[y0..y1] {
            if n > 0 {
                rs = rs.min(ymin);
                re = re.max(ymin + n);
            }
        }
        if rs != usize::MAX {
            max_src_rows = max_src_rows.max(re - rs);
        }
    }
    let mut h_buf = vec![0u8; max_src_rows * ow];
    let mut luma_buf = if channels == crate::Channels::Gray {
        Vec::new()
    } else {
        vec![0u8; STRIP.min(h) * w]
    };
    let mut acc = vec![0i32; ow];
    let mut row_out = vec![0u8; ow];
    let mut cached_start = 0usize;
    let mut cached_end = 0usize;

    for y0 in (0..oh).step_by(STRIP) {
        let y1 = (y0 + STRIP).min(oh);
        let mut r_start = usize::MAX;
        let mut r_end = 0usize;
        for &(ymin, n) in &v.bounds[y0..y1] {
            if n > 0 {
                r_start = r_start.min(ymin);
                r_end = r_end.max(ymin + n);
            }
        }
        if r_start == usize::MAX {
            for _ in y0..y1 {
                row_out.fill(clip8(1i32 << (PRECISION_BITS - 1)));
                count_row(&row_out, &mut hists);
            }
            continue;
        }

        let (fetch_start, dst_offset) = if r_start >= cached_start && r_start < cached_end {
            let keep = cached_end.min(r_end) - r_start;
            let shift = r_start - cached_start;
            if shift > 0 {
                h_buf.copy_within(shift * ow..(shift + keep) * ow, 0);
            }
            (r_start + keep, keep)
        } else {
            (r_start, 0)
        };

        let missing = r_end - fetch_start;
        if missing > 0 {
            let mut written = dst_offset;
            for chunk_start in (fetch_start..r_end).step_by(STRIP) {
                let rows = STRIP.min(r_end - chunk_start);
                let dst = &mut h_buf[written * ow..(written + rows) * ow];
                if let Some((bounds, weights)) = packed_h.as_ref() {
                    if channels == crate::Channels::Gray {
                        horizontal_pass_1(
                            dst,
                            data,
                            w,
                            chunk_start..chunk_start + rows,
                            bounds,
                            weights,
                        );
                    } else {
                        let luma_dst = &mut luma_buf[..rows * w];
                        to_luma_slice(
                            &data[chunk_start * w * c..(chunk_start + rows) * w * c],
                            channels,
                            luma_dst,
                        );
                        horizontal_pass_1(dst, luma_dst, w, 0..rows, bounds, weights);
                    }
                } else if channels == crate::Channels::Gray {
                    dst.copy_from_slice(&data[chunk_start * w..(chunk_start + rows) * w]);
                } else {
                    to_luma_slice(
                        &data[chunk_start * w * c..(chunk_start + rows) * w * c],
                        channels,
                        dst,
                    );
                }
                written += rows;
            }
        }
        cached_start = r_start;
        cached_end = r_end;

        for y in y0..y1 {
            let (ymin, n) = v.bounds[y];
            let wi = &v.k[y * v.ksize..y * v.ksize + n];
            vertical_row(&h_buf, ow, r_start, ymin, wi, &mut acc, &mut row_out);
            count_row(&row_out, &mut hists);
        }
    }

    std::array::from_fn(|i| hists.iter().map(|hist| hist[i]).sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Channels;

    fn ref_horizontal(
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
        for (dst, r) in out.chunks_exact_mut(nc * c).zip(rows) {
            let row = &src[r * sw * c..(r + 1) * sw * c];
            for (j, &x) in cols.iter().enumerate() {
                let (xmin, xmax) = h.bounds[x];
                for ch in 0..c {
                    let mut acc = 1i32 << (PRECISION_BITS - 1);
                    for i in 0..xmax {
                        acc += row[(xmin + i) * c + ch] as i32 * h.k[x * h.ksize + i];
                    }
                    dst[j * c + ch] = clip8(acc);
                }
            }
        }
        out
    }

    fn ref_premultiply(rgba: &[u8]) -> Vec<u8> {
        let mut out = rgba.to_vec();
        for px in out.as_chunks_mut::<4>().0 {
            let a = px[3] as u32;
            for v in &mut px[..3] {
                *v = muldiv255(*v as u32, a) as u8;
            }
        }
        out
    }

    fn ref_resize(
        src: Plane<'_>,
        (ow, oh): (usize, usize),
        filter: Filter,
        cols: &[usize],
        premultiply_rgba: bool,
    ) -> Vec<u8> {
        let owned;
        let data = if premultiply_rgba && src.channels == 4 && (ow, oh) != (src.width, src.height) {
            owned = ref_premultiply(src.data);
            owned.as_slice()
        } else {
            src.data
        };
        let horiz = (ow != src.width).then(|| precompute(src.width, ow, filter));
        let vert = (oh != src.height).then(|| precompute(src.height, oh, filter));
        let vertical_first =
            src.height > oh && (src.height - oh) as i64 > (src.width as i64 - ow as i64) * 2;
        let mut out = if let Some(v) = vert {
            if vertical_first {
                let tmp = vertical(data, src.width * src.channels, 0, &v, oh);
                ref_horizontal(&tmp, src.width, src.channels, 0..oh, horiz.as_ref(), cols)
            } else {
                let (b0, _) = v.bounds[0];
                let (bl, nl) = v.bounds[oh - 1];
                let tmp = ref_horizontal(
                    data,
                    src.width,
                    src.channels,
                    b0..bl + nl,
                    horiz.as_ref(),
                    cols,
                );
                vertical(&tmp, cols.len() * src.channels, b0, &v, oh)
            }
        } else {
            ref_horizontal(
                data,
                src.width,
                src.channels,
                0..src.height,
                horiz.as_ref(),
                cols,
            )
        };
        if premultiply_rgba && src.channels == 4 && (ow, oh) != (src.width, src.height) {
            unpremultiply(&mut out);
        }
        out
    }

    fn make_pattern(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (x >> 33) as u8
            })
            .collect()
    }

    #[test]
    fn white_coeffs_opaque_matches_luma() {
        for r in (0..=255u8).step_by(5) {
            for g in (0..=255u8).step_by(17) {
                for b in (0..=255u8).step_by(17) {
                    assert_eq!(composite_white_luma(&[r, g, b, 255]), luma(r, g, b));
                }
            }
        }
        for c in 0..=255u8 {
            assert_eq!(composite_white_luma(&[c, c, c, 255]), c);
        }
    }

    #[test]
    fn to_luma_slice_matches_scalar_across_widths_and_alphas() {
        for w in 0..=65 {
            // Gray
            let g = make_pattern(w, 1 + w as u64);
            let mut got = vec![0u8; w];
            to_luma_slice(&g, Channels::Gray, &mut got);
            assert_eq!(got, g, "gray w={w}");

            // RGB
            let rgb = make_pattern(w * 3, 100 + w as u64);
            let want: Vec<u8> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| luma(p[0], p[1], p[2]))
                .collect();
            let mut got = vec![0u8; w];
            to_luma_slice(&rgb, Channels::Rgb, &mut got);
            assert_eq!(got, want, "rgb w={w}");

            // RGBA: random alpha, all opaque, all transparent, single non-255 per lane
            let mut rgba = make_pattern(w * 4, 200 + w as u64);
            let want: Vec<u8> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(composite_white_luma)
                .collect();
            to_luma_slice(&rgba, Channels::Rgba, &mut got);
            assert_eq!(got, want, "rgba random w={w}");

            for px in rgba.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }
            let want: Vec<u8> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(composite_white_luma)
                .collect();
            to_luma_slice(&rgba, Channels::Rgba, &mut got);
            assert_eq!(got, want, "rgba opaque w={w}");

            for px in rgba.as_chunks_mut::<4>().0 {
                px[3] = 0;
            }
            to_luma_slice(&rgba, Channels::Rgba, &mut got);
            assert!(got.iter().all(|&v| v == 255), "rgba zero alpha w={w}");
        }

        // Single non-255 alpha in each of the 16 lanes
        for lane in 0..16 {
            let mut rgba = make_pattern(19 * 4, 900 + lane as u64);
            for px in rgba.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }
            rgba[lane * 4 + 3] = 123;
            let want: Vec<u8> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(composite_white_luma)
                .collect();
            let mut got = vec![0u8; 19];
            to_luma_slice(&rgba, Channels::Rgba, &mut got);
            assert_eq!(got, want, "rgba single lane={lane}");
        }
    }

    #[test]
    fn resize_cols_matches_reference_exactly() {
        let shapes = [
            // vertical_first = false (downscale both)
            (100, 140, 60, 84),
            // vertical_first = true (height shrinks > 2x width shrink)
            (100, 200, 80, 40),
            // ow == sw, vertical_first = true
            (80, 160, 80, 40),
            // oh == sh (horizontal only)
            (100, 60, 60, 60),
            // identity
            (64, 48, 64, 48),
            // upscale both
            (30, 40, 60, 80),
            // odd sizes
            (37, 53, 21, 17),
            // upscale width, downscale height
            (25, 90, 40, 30),
        ];

        for filter in [Filter::Box, Filter::Bilinear] {
            for channels in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
                let c = channels.count();
                for &(sw, sh, ow, oh) in &shapes {
                    let data = make_pattern(sw * sh * c, (sw * 31 + sh * 17 + c) as u64);
                    let src = Plane {
                        data: &data,
                        width: sw,
                        height: sh,
                        channels: c,
                    };
                    let margin = (ow / 6).max(1).min(ow / 2);
                    let col_sets: [Vec<usize>; 3] = [
                        (0..margin).chain(ow - margin..ow).collect(),
                        (ow / 4..(ow / 4 + margin).min(ow)).collect(),
                        (0..ow).collect(),
                    ];
                    let premul_modes: &[bool] = if channels == Channels::Rgba {
                        &[false, true]
                    } else {
                        &[false]
                    };
                    for cols in &col_sets {
                        for &premul in premul_modes {
                            let got = resize_cols(src, (ow, oh), filter, cols, premul);
                            let want = ref_resize(src, (ow, oh), filter, cols, premul);
                            assert_eq!(
                                got,
                                want,
                                "c={c} {sw}x{sh}->{ow}x{oh} premul={premul} nc={}",
                                cols.len()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn luma_bilinear_histogram_matches_reference_exactly() {
        let cases = [
            // Case A: no vert, no horiz
            (1, 1, 1, 1),
            (17, 19, 17, 19),
            // Case A: horiz only
            (97, 45, 53, 45),
            // Case B: horiz-first downscale (typical manga page)
            (140, 200, 84, 120),
            (103, 141, 61, 85),
            // Case B: vertical-only, !vertical_first (upscale)
            (40, 30, 40, 60),
            // Case B: upscale both
            (19, 23, 41, 53),
            // Case C: vertical-first
            (40, 200, 24, 120),
            (40, 120, 40, 50),
            // Larger strip-boundary case (> 32 rows)
            (120, 240, 72, 144),
        ];

        for channels in [Channels::Gray, Channels::Rgb, Channels::Rgba] {
            let c = channels.count();
            for &(sw, sh, ow, oh) in &cases {
                let data = make_pattern(sw * sh * c, (sw * 13 + sh * 29 + ow + c) as u64);
                let got = luma_bilinear_histogram(&data, sw, sh, channels, (ow, oh));

                let ref_luma: Vec<u8> = match channels {
                    Channels::Gray => data.clone(),
                    Channels::Rgb => data
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|p| luma(p[0], p[1], p[2]))
                        .collect(),
                    Channels::Rgba => data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(composite_white_luma)
                        .collect(),
                };
                let cols: Vec<usize> = (0..ow).collect();
                let resized = ref_resize(
                    Plane {
                        data: &ref_luma,
                        width: sw,
                        height: sh,
                        channels: 1,
                    },
                    (ow, oh),
                    Filter::Bilinear,
                    &cols,
                    false,
                );
                let mut want = [0usize; 256];
                for &v in &resized {
                    want[v as usize] += 1;
                }
                assert_eq!(got, want, "c={c} {sw}x{sh}->{ow}x{oh}");
            }
        }
    }
}
