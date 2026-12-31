//! SIMD kernels for OGSOX v2 convolutions.
//!
//! Every kernel keeps exact ascending reduction order without fused
//! multiply-add by default so outputs match the scalar loops bit for bit;
//! enabling the `fma` feature switches `ogsox_v2` convs to fused multiply-add.

use crate::math::{dense_transposed, relu_in_place};

use super::backbones::{Stem, StemBlock};
use super::gray::is_low_chroma_scalar;

/// Reduce one 4x4 block of interleaved RGB/RGBA pixels.
pub(super) fn stem_block(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
    avx8_stem: &Stem,
    struct_stem: &Stem,
) -> StemBlock {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        // SAFETY: `Page::padded` guarantees `(x..x+4, y..y+4)` is in bounds
        // for `width` and `channels`, and NEON is part of aarch64.
        return unsafe { neon::stem_block(pixels, width, channels, x, y, avx8_stem, struct_stem) };
    }
    stem_block_scalar(pixels, width, channels, x, y, avx8_stem, struct_stem)
}

fn stem_block_scalar(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
    avx8_stem: &Stem,
    struct_stem: &Stem,
) -> StemBlock {
    let mut block_pixels = [[0u8; 3]; 16];
    for (dy, row) in block_pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let start = ((y + dy) * width + x) * channels;
        for (out, pixel) in row
            .iter_mut()
            .zip(pixels[start..][..4 * channels].chunks_exact(channels))
        {
            *out = [pixel[0], pixel[1], pixel[2]];
        }
    }
    let unit = |pixel: [u8; 3]| pixel.map(|value| f32::from(value) * (1.0 / 255.0));
    let absolute =
        |stem: &Stem, pixel: [u8; 3]| -> [f32; 8] { stem.eval(unit(pixel)).map(f32::abs) };
    let differences = |pixel: [u8; 3]| {
        let [r, g, b] = unit(pixel);
        [r - g, g - b, r - b]
    };

    let first = block_pixels[0];
    if block_pixels.iter().all(|&pixel| pixel == first) {
        // Margins and flat fills need each stem once, not sixteen times.
        let d = differences(first);
        let avx8 = absolute(avx8_stem, first);
        return StemBlock {
            mean_rgb: unit(first),
            max_d: d,
            min_d: d,
            green_range: 0.0,
            quarter_mid: d.map(|d| (2.0 * d).abs()),
            avx8_max: avx8,
            avx8_mean: avx8,
            struct_max: absolute(struct_stem, first),
            solid: Some(first),
        };
    }

    let mut sums = [0u32; 3];
    let mut green = (u8::MAX, u8::MIN);
    let mut quarters = [[(f32::NEG_INFINITY, f32::INFINITY); 3]; 4];
    let mut block = StemBlock {
        max_d: [f32::NEG_INFINITY; 3],
        min_d: [f32::INFINITY; 3],
        ..StemBlock::default()
    };
    for (index, &pixel) in block_pixels.iter().enumerate() {
        let quarter = &mut quarters[index / 8 * 2 + index % 4 / 2];
        for ((sum, value), ((max, min), d)) in sums
            .iter_mut()
            .zip(pixel)
            .zip(quarter.iter_mut().zip(differences(pixel)))
        {
            *sum += u32::from(value);
            *max = max.max(d);
            *min = min.min(d);
        }
        green = (green.0.min(pixel[1]), green.1.max(pixel[1]));
        let avx8 = absolute(avx8_stem, pixel);
        let struct_v2 = absolute(struct_stem, pixel);
        for i in 0..8 {
            block.avx8_max[i] = block.avx8_max[i].max(avx8[i]);
            block.avx8_mean[i] += avx8[i];
            block.struct_max[i] = block.struct_max[i].max(struct_v2[i]);
        }
    }
    for quarter in quarters {
        for (i, (max, min)) in quarter.into_iter().enumerate() {
            block.max_d[i] = block.max_d[i].max(max);
            block.min_d[i] = block.min_d[i].min(min);
            block.quarter_mid[i] = block.quarter_mid[i].max((max + min).abs());
        }
    }
    block.mean_rgb = sums.map(|sum| sum as f32 * (1.0 / (16.0 * 255.0)));
    block.green_range = f32::from(green.1 - green.0) * (1.0 / 255.0);
    block.avx8_mean = block.avx8_mean.map(|sum| sum * (1.0 / 16.0));
    block
}

/// Whether at most `max_stray` pixels have red or blue further than
/// `max_delta` from green.
pub(super) fn is_low_chroma(
    pixels: &[u8],
    channels: usize,
    max_delta: u8,
    max_stray: usize,
) -> bool {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        // SAFETY: NEON is part of the aarch64 baseline and the function checks
        // remaining chunk lengths before every load.
        return unsafe { neon::is_low_chroma(pixels, channels, max_delta, max_stray) };
    }
    is_low_chroma_scalar(pixels, channels, max_delta, max_stray)
}

/// `out = relu(conv1x1(input, weight, bias))` over `pixels` positions.
///
/// `weight` is stored transposed as `(inputs, outputs)`.
pub(super) fn conv_relu(
    input: &[f32],
    weight: &[f32],
    outputs: usize,
    inputs: usize,
    bias: &[f32],
    out: &mut [f32],
) {
    assert_eq!(weight.len(), inputs * outputs);
    assert_eq!(bias.len(), outputs);
    let count = input.len() / inputs;
    assert_eq!(input.len(), count * inputs);
    assert_eq!(out.len(), count * outputs);

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice lengths were checked above and NEON is part of the
        // aarch64 baseline.
        unsafe {
            match outputs {
                16 => {
                    neon::conv_relu_batched::<4, 4, false>(
                        input,
                        weight,
                        inputs,
                        bias,
                        &[],
                        &[],
                        out,
                    );
                    return;
                }
                24 => {
                    neon::conv_relu_batched::<6, 4, false>(
                        input,
                        weight,
                        inputs,
                        bias,
                        &[],
                        &[],
                        out,
                    );
                    return;
                }
                32 => {
                    neon::conv_relu_batched::<8, 2, false>(
                        input,
                        weight,
                        inputs,
                        bias,
                        &[],
                        &[],
                        out,
                    );
                    return;
                }
                48 => {
                    neon::conv_relu_batched::<12, 2, false>(
                        input,
                        weight,
                        inputs,
                        bias,
                        &[],
                        &[],
                        out,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    conv_relu_scalar(input, weight, outputs, inputs, bias, out);
}

/// `out = skip + scale * relu(conv1x1(input, weight, bias))` over `pixels`.
///
/// Fuses the residual add/scale so the tensor is written once instead of
/// making a second pass over `input` and `out`.
pub(super) fn conv_relu_residual(
    input: &[f32],
    weight: &[f32],
    inputs: usize,
    bias: &[f32],
    skip: &[f32],
    scale: &[f32],
    out: &mut [f32],
) {
    let channels = scale.len();
    assert_eq!(weight.len(), inputs * channels);
    assert_eq!(bias.len(), channels);
    assert_eq!(skip.len(), out.len());
    let count = input.len() / inputs;
    assert_eq!(input.len(), count * inputs);
    assert_eq!(out.len(), count * channels);

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice lengths were checked above and NEON is part of the
        // aarch64 baseline.
        unsafe {
            match channels {
                16 => {
                    neon::conv_relu_batched::<4, 4, true>(
                        input, weight, inputs, bias, skip, scale, out,
                    );
                    return;
                }
                24 => {
                    neon::conv_relu_batched::<6, 4, true>(
                        input, weight, inputs, bias, skip, scale, out,
                    );
                    return;
                }
                32 => {
                    neon::conv_relu_batched::<8, 2, true>(
                        input, weight, inputs, bias, skip, scale, out,
                    );
                    return;
                }
                48 => {
                    neon::conv_relu_batched::<12, 2, true>(
                        input, weight, inputs, bias, skip, scale, out,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    conv_relu_residual_scalar(input, weight, inputs, bias, skip, scale, out);
}

/// 3x3 depthwise convolution with reflected edges, for `side >= 2`.
///
/// `weight` is stored as `(9, channels)`.
pub(super) fn depthwise_reflect(
    input: &[f32],
    side: usize,
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    let channels = bias.len();
    assert!(side >= 2);
    assert_eq!(weight.len(), 9 * channels);
    assert_eq!(input.len(), side * side * channels);
    assert_eq!(out.len(), side * side * channels);

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice lengths and `side >= 2` were checked above, and NEON
        // is part of the aarch64 baseline.
        unsafe {
            match channels {
                16 => {
                    neon::depthwise_reflect::<4>(input, side, weight, bias, out);
                    return;
                }
                24 => {
                    neon::depthwise_reflect::<6>(input, side, weight, bias, out);
                    return;
                }
                32 => {
                    neon::depthwise_reflect::<8>(input, side, weight, bias, out);
                    return;
                }
                48 => {
                    neon::depthwise_reflect::<12>(input, side, weight, bias, out);
                    return;
                }
                _ => {}
            }
        }
    }

    depthwise_reflect_scalar(input, side, weight, bias, out);
}

fn conv_relu_scalar(
    input: &[f32],
    weight: &[f32],
    outputs: usize,
    inputs: usize,
    bias: &[f32],
    out: &mut [f32],
) {
    for (x, y) in input
        .chunks_exact(inputs)
        .zip(out.chunks_exact_mut(outputs))
    {
        dense_transposed(x, weight, outputs, inputs, bias, y);
        relu_in_place(y);
    }
}

fn conv_relu_residual_scalar(
    input: &[f32],
    weight: &[f32],
    inputs: usize,
    bias: &[f32],
    skip: &[f32],
    scale: &[f32],
    out: &mut [f32],
) {
    let channels = scale.len();
    for ((x, y), skip) in input
        .chunks_exact(inputs)
        .zip(out.chunks_exact_mut(channels))
        .zip(skip.chunks_exact(channels))
    {
        dense_transposed(x, weight, channels, inputs, bias, y);
        relu_in_place(y);
        for ((out, skip), scale) in y.iter_mut().zip(skip).zip(scale) {
            *out = skip + scale * *out;
        }
    }
}

fn depthwise_reflect_scalar(
    input: &[f32],
    side: usize,
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    let channels = bias.len();
    let around = |at: usize| {
        let before = if at == 0 { 1 } else { at - 1 };
        let after = if at + 1 == side { side - 2 } else { at + 1 };
        [before, at, after]
    };
    for (index, out) in out.chunks_exact_mut(channels).enumerate() {
        out.copy_from_slice(bias);
        let mut kernel = weight.chunks_exact(channels);
        for y in around(index / side) {
            for (x, weights) in around(index % side).into_iter().zip(&mut kernel) {
                let pixel = &input[(y * side + x) * channels..][..channels];
                for ((out, value), weight) in out.iter_mut().zip(pixel).zip(weights) {
                    *out += value * weight;
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::super::backbones::{Stem, StemBlock};
    use super::is_low_chroma_scalar;

    /// Multiply-accumulate matching scalar order by default, or fused when
    /// the `fma` feature is enabled.
    #[inline(always)]
    unsafe fn mla(acc: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
        #[cfg(feature = "fma")]
        unsafe {
            vfmaq_f32(acc, a, b)
        }
        #[cfg(not(feature = "fma"))]
        unsafe {
            vaddq_f32(acc, vmulq_f32(a, b))
        }
    }

    #[inline(always)]
    unsafe fn mla_laneq<const LANE: i32>(
        acc: float32x4_t,
        a: float32x4_t,
        b: float32x4_t,
    ) -> float32x4_t {
        #[cfg(feature = "fma")]
        unsafe {
            vfmaq_laneq_f32::<LANE>(acc, a, b)
        }
        #[cfg(not(feature = "fma"))]
        unsafe {
            vaddq_f32(acc, vmulq_laneq_f32::<LANE>(a, b))
        }
    }

    /// Reduce a 2x2-quarter-grouped difference channel to `(max, min, quarter_mid)`.
    #[inline(always)]
    unsafe fn diff_stats(lo: int16x8_t, hi: int16x8_t, scale: f32) -> (f32, f32, f32) {
        unsafe {
            let max_v = vmaxq_s16(lo, hi);
            let min_v = vminq_s16(lo, hi);
            let max_d = f32::from(vmaxvq_s16(max_v)) * scale;
            let min_d = f32::from(vminvq_s16(min_v)) * scale;
            // Each quarter occupies four contiguous lanes in `lo` or `hi`.
            let qmax = vpmaxq_s16(lo, hi);
            let qmax = vpmaxq_s16(qmax, qmax);
            let qmin = vpminq_s16(lo, hi);
            let qmin = vpminq_s16(qmin, qmin);
            let mid = vabs_s16(vadd_s16(vget_low_s16(qmax), vget_low_s16(qmin)));
            let quarter_mid = f32::from(vmaxv_s16(mid)) * scale;
            (max_d, min_d, quarter_mid)
        }
    }

    /// Evaluate a 3->8 stem over 16 pixels (four `float32x4_t` quarters),
    /// broadcasting each weight once across all four quarters instead of
    /// reloading it per quarter.
    #[inline(always)]
    unsafe fn eval_stem_16(
        stem: &Stem,
        pixels: &[(float32x4_t, float32x4_t, float32x4_t); 4],
        max_out: &mut [f32; 8],
        mean_out: Option<&mut [f32; 8]>,
    ) {
        let ([wr, wg, wb], bias) = stem.weights();
        unsafe {
            match mean_out {
                Some(mean) => {
                    for (o, (mx, mn)) in max_out.iter_mut().zip(mean.iter_mut()).enumerate() {
                        let bv = vdupq_n_f32(bias[o]);
                        let wrv = vdupq_n_f32(wr[o]);
                        let wgv = vdupq_n_f32(wg[o]);
                        let wbv = vdupq_n_f32(wb[o]);
                        let mut max_v = vdupq_n_f32(0.0);
                        let mut sum_v = vdupq_n_f32(0.0);
                        for &(rf, gf, bf) in pixels {
                            let v = vaddq_f32(
                                vaddq_f32(vaddq_f32(bv, vmulq_f32(rf, wrv)), vmulq_f32(gf, wgv)),
                                vmulq_f32(bf, wbv),
                            );
                            let av = vabsq_f32(v);
                            max_v = vmaxq_f32(max_v, av);
                            sum_v = vaddq_f32(sum_v, av);
                        }
                        *mx = vmaxvq_f32(max_v);
                        *mn = vaddvq_f32(sum_v) * (1.0 / 16.0);
                    }
                }
                None => {
                    for (o, mx) in max_out.iter_mut().enumerate() {
                        let bv = vdupq_n_f32(bias[o]);
                        let wrv = vdupq_n_f32(wr[o]);
                        let wgv = vdupq_n_f32(wg[o]);
                        let wbv = vdupq_n_f32(wb[o]);
                        let mut max_v = vdupq_n_f32(0.0);
                        for &(rf, gf, bf) in pixels {
                            let v = vaddq_f32(
                                vaddq_f32(vaddq_f32(bv, vmulq_f32(rf, wrv)), vmulq_f32(gf, wgv)),
                                vmulq_f32(bf, wbv),
                            );
                            let av = vabsq_f32(v);
                            max_v = vmaxq_f32(max_v, av);
                        }
                        *mx = vmaxvq_f32(max_v);
                    }
                }
            }
        }
    }

    /// Reduce one 4x4 block of interleaved RGB or RGBA pixels.
    ///
    /// # Safety
    ///
    /// Caller guarantees `(x..x+4, y..y+4)` is inside `pixels` with row width
    /// `width` and `channels` equal to 3 or 4.
    pub(super) unsafe fn stem_block(
        pixels: &[u8],
        width: usize,
        channels: usize,
        x: usize,
        y: usize,
        avx8_stem: &Stem,
        struct_stem: &Stem,
    ) -> StemBlock {
        const INV_255: f32 = 1.0 / 255.0;
        const INV_4080: f32 = 1.0 / (16.0 * 255.0);

        // Load in 2x2-quarter order so each quarter is four contiguous lanes:
        // [q0 (0,0)(0,1)(1,0)(1,1), q1 (0,2)(0,3)(1,2)(1,3), q2 ..., q3 ...].
        let mut r = [0u8; 16];
        let mut g = [0u8; 16];
        let mut b = [0u8; 16];
        let row_bytes = width * channels;
        let base = unsafe { pixels.as_ptr().add(y * row_bytes + x * channels) };
        let dst = [(0usize, 4usize), (2, 6), (8, 12), (10, 14)];
        for (dy, (q_left, q_right)) in dst.into_iter().enumerate() {
            let row = unsafe { base.add(dy * row_bytes) };
            for dx in 0..2 {
                let p = unsafe { row.add(dx * channels) };
                r[q_left + dx] = unsafe { *p };
                g[q_left + dx] = unsafe { *p.add(1) };
                b[q_left + dx] = unsafe { *p.add(2) };
            }
            for dx in 0..2 {
                let p = unsafe { row.add((dx + 2) * channels) };
                r[q_right + dx] = unsafe { *p };
                g[q_right + dx] = unsafe { *p.add(1) };
                b[q_right + dx] = unsafe { *p.add(2) };
            }
        }

        let (rv, gv, bv) = unsafe {
            (
                vld1q_u8(r.as_ptr()),
                vld1q_u8(g.as_ptr()),
                vld1q_u8(b.as_ptr()),
            )
        };
        let is_solid = unsafe {
            vminvq_u8(rv) == vmaxvq_u8(rv)
                && vminvq_u8(gv) == vmaxvq_u8(gv)
                && vminvq_u8(bv) == vmaxvq_u8(bv)
        };
        if is_solid {
            let first = [r[0], g[0], b[0]];
            let unit = first.map(|value| f32::from(value) * INV_255);
            let d = [unit[0] - unit[1], unit[1] - unit[2], unit[0] - unit[2]];
            let avx8 = avx8_stem.eval(unit).map(f32::abs);
            let struct_max = struct_stem.eval(unit).map(f32::abs);
            return StemBlock {
                mean_rgb: unit,
                max_d: d,
                min_d: d,
                green_range: 0.0,
                quarter_mid: d.map(|v| (2.0 * v).abs()),
                avx8_max: avx8,
                avx8_mean: avx8,
                struct_max,
                solid: Some(first),
            };
        }

        let (sum_r, sum_g, sum_b, g_range) = unsafe {
            (
                u32::from(vaddlvq_u8(rv)),
                u32::from(vaddlvq_u8(gv)),
                u32::from(vaddlvq_u8(bv)),
                vmaxvq_u8(gv) - vminvq_u8(gv),
            )
        };

        let (r_lo_u, r_hi_u, g_lo_u, g_hi_u, b_lo_u, b_hi_u) = unsafe {
            (
                vmovl_u8(vget_low_u8(rv)),
                vmovl_high_u8(rv),
                vmovl_u8(vget_low_u8(gv)),
                vmovl_high_u8(gv),
                vmovl_u8(vget_low_u8(bv)),
                vmovl_high_u8(bv),
            )
        };

        let (max_d, min_d, quarter_mid) = unsafe {
            let r_lo = vreinterpretq_s16_u16(r_lo_u);
            let r_hi = vreinterpretq_s16_u16(r_hi_u);
            let g_lo = vreinterpretq_s16_u16(g_lo_u);
            let g_hi = vreinterpretq_s16_u16(g_hi_u);
            let b_lo = vreinterpretq_s16_u16(b_lo_u);
            let b_hi = vreinterpretq_s16_u16(b_hi_u);

            let (mx0, mn0, qm0) = diff_stats(vsubq_s16(r_lo, g_lo), vsubq_s16(r_hi, g_hi), INV_255);
            let (mx1, mn1, qm1) = diff_stats(vsubq_s16(g_lo, b_lo), vsubq_s16(g_hi, b_hi), INV_255);
            let (mx2, mn2, qm2) = diff_stats(vsubq_s16(r_lo, b_lo), vsubq_s16(r_hi, b_hi), INV_255);
            ([mx0, mx1, mx2], [mn0, mn1, mn2], [qm0, qm1, qm2])
        };

        let inv255 = unsafe { vdupq_n_f32(INV_255) };
        let quarters = unsafe {
            [
                (
                    vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r_lo_u))), inv255),
                    vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g_lo_u))), inv255),
                    vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_lo_u))), inv255),
                ),
                (
                    vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(r_lo_u)), inv255),
                    vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(g_lo_u)), inv255),
                    vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(b_lo_u)), inv255),
                ),
                (
                    vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r_hi_u))), inv255),
                    vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g_hi_u))), inv255),
                    vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_hi_u))), inv255),
                ),
                (
                    vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(r_hi_u)), inv255),
                    vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(g_hi_u)), inv255),
                    vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(b_hi_u)), inv255),
                ),
            ]
        };

        let mut avx8_max = [0.0f32; 8];
        let mut avx8_mean = [0.0f32; 8];
        let mut struct_max = [0.0f32; 8];
        unsafe {
            eval_stem_16(avx8_stem, &quarters, &mut avx8_max, Some(&mut avx8_mean));
            eval_stem_16(struct_stem, &quarters, &mut struct_max, None);
        }

        StemBlock {
            mean_rgb: [
                sum_r as f32 * INV_4080,
                sum_g as f32 * INV_4080,
                sum_b as f32 * INV_4080,
            ],
            max_d,
            min_d,
            green_range: f32::from(g_range) * INV_255,
            quarter_mid,
            avx8_max,
            avx8_mean,
            struct_max,
            solid: None,
        }
    }

    /// Check 16 pixels per iteration; only count lanes when a violation occurs.
    ///
    /// # Safety
    ///
    /// Caller guarantees `channels` is 3 or 4.
    pub(super) unsafe fn is_low_chroma(
        pixels: &[u8],
        channels: usize,
        max_delta: u8,
        max_stray: usize,
    ) -> bool {
        let threshold = unsafe { vdupq_n_u8(max_delta) };
        let chunk_bytes = 16 * channels;
        let mut ptr = pixels.as_ptr();
        let mut remaining = pixels.len();
        let mut strays = 0usize;

        while remaining >= chunk_bytes {
            // SAFETY: `remaining >= 16 * channels`.
            let (r, g, b) = unsafe {
                if channels == 3 {
                    let v = vld3q_u8(ptr);
                    (v.0, v.1, v.2)
                } else {
                    let v = vld4q_u8(ptr);
                    (v.0, v.1, v.2)
                }
            };
            let exceed = unsafe {
                let max_diff = vmaxq_u8(vabdq_u8(r, g), vabdq_u8(b, g));
                vcgtq_u8(max_diff, threshold)
            };
            if unsafe { vmaxvq_u8(exceed) } != 0 {
                let count = unsafe { usize::from(vaddvq_u8(vshrq_n_u8::<7>(exceed))) };
                strays = strays.saturating_add(count);
                if strays > max_stray {
                    return false;
                }
            }
            ptr = unsafe { ptr.add(chunk_bytes) };
            remaining -= chunk_bytes;
        }

        let tail = unsafe { std::slice::from_raw_parts(ptr, remaining) };
        let allowed = max_stray - strays;
        is_low_chroma_scalar(tail, channels, max_delta, allowed)
    }

    /// Compute `PIXELS` positions and `OUT_VECS * 4` output channels per step,
    /// loading each weight vector once per pixel batch and keeping all
    /// `PIXELS * OUT_VECS` accumulators in registers.
    ///
    /// # Safety
    ///
    /// Caller guarantees:
    /// - `weight.len() == inputs * OUT_VECS * 4`
    /// - `bias.len() == OUT_VECS * 4`
    /// - `input.len() == count * inputs`, `out.len() == count * OUT_VECS * 4`
    /// - if `RESIDUAL`, `skip.len() == out.len()` and `scale.len() == OUT_VECS * 4`.
    pub(super) unsafe fn conv_relu_batched<
        const OUT_VECS: usize,
        const PIXELS: usize,
        const RESIDUAL: bool,
    >(
        input: &[f32],
        weight: &[f32],
        inputs: usize,
        bias: &[f32],
        skip: &[f32],
        scale: &[f32],
        out: &mut [f32],
    ) {
        let outputs = OUT_VECS * 4;
        let count = out.len() / outputs;
        let zero = unsafe { vdupq_n_f32(0.0) };

        let mut bias_v = [zero; OUT_VECS];
        let mut scale_v = [zero; OUT_VECS];
        for (g, (bv, sv)) in bias_v.iter_mut().zip(&mut scale_v).enumerate() {
            *bv = unsafe { vld1q_f32(bias.as_ptr().add(g * 4)) };
            if RESIDUAL {
                *sv = unsafe { vld1q_f32(scale.as_ptr().add(g * 4)) };
            }
        }

        let mut p = 0usize;
        let w_base = weight.as_ptr();
        let in_base = input.as_ptr();
        let out_base = out.as_mut_ptr();
        let skip_base = skip.as_ptr();

        while p + PIXELS <= count {
            let mut acc = [[zero; OUT_VECS]; PIXELS];
            let mut c = 0usize;
            while c + 4 <= inputs {
                unsafe {
                    // Load four input columns per pixel so `fmul` can index
                    // lanes directly without scalar broadcasts.
                    let mut xv = [zero; PIXELS];
                    for (px, slot) in xv.iter_mut().enumerate() {
                        *slot = vld1q_f32(in_base.add((p + px) * inputs + c));
                    }
                    let wp = w_base.add(c * outputs);
                    for g in 0..OUT_VECS {
                        let w0 = vld1q_f32(wp.add(g * 4));
                        for (row, &x) in acc.iter_mut().zip(&xv) {
                            row[g] = mla_laneq::<0>(row[g], w0, x);
                        }
                    }
                    let wp = w_base.add((c + 1) * outputs);
                    for g in 0..OUT_VECS {
                        let w1 = vld1q_f32(wp.add(g * 4));
                        for (row, &x) in acc.iter_mut().zip(&xv) {
                            row[g] = mla_laneq::<1>(row[g], w1, x);
                        }
                    }
                    let wp = w_base.add((c + 2) * outputs);
                    for g in 0..OUT_VECS {
                        let w2 = vld1q_f32(wp.add(g * 4));
                        for (row, &x) in acc.iter_mut().zip(&xv) {
                            row[g] = mla_laneq::<2>(row[g], w2, x);
                        }
                    }
                    let wp = w_base.add((c + 3) * outputs);
                    for g in 0..OUT_VECS {
                        let w3 = vld1q_f32(wp.add(g * 4));
                        for (row, &x) in acc.iter_mut().zip(&xv) {
                            row[g] = mla_laneq::<3>(row[g], w3, x);
                        }
                    }
                }
                c += 4;
            }
            while c < inputs {
                unsafe {
                    let mut xv = [zero; PIXELS];
                    for (px, slot) in xv.iter_mut().enumerate() {
                        *slot = vld1q_dup_f32(in_base.add((p + px) * inputs + c));
                    }
                    let wp = w_base.add(c * outputs);
                    for g in 0..OUT_VECS {
                        let wv = vld1q_f32(wp.add(g * 4));
                        for (row, &x) in acc.iter_mut().zip(&xv) {
                            row[g] = mla(row[g], wv, x);
                        }
                    }
                }
                c += 1;
            }
            for (px, row) in acc.into_iter().enumerate() {
                let op = unsafe { out_base.add((p + px) * outputs) };
                let sp = unsafe { skip_base.add((p + px) * outputs) };
                for (g, ((a, &b), &sc)) in row.into_iter().zip(&bias_v).zip(&scale_v).enumerate() {
                    unsafe {
                        let sum = vaddq_f32(a, b);
                        // Matches scalar `if value < 0.0 { 0.0 } else { value }`
                        // bit for bit, including -0.0 and NaN.
                        let mask = vcltq_f32(sum, zero);
                        let relu = vbslq_f32(mask, zero, sum);
                        let result = if RESIDUAL {
                            let sk = vld1q_f32(sp.add(g * 4));
                            mla(sk, sc, relu)
                        } else {
                            relu
                        };
                        vst1q_f32(op.add(g * 4), result);
                    }
                }
            }
            p += PIXELS;
        }

        // Remaining pixels (< PIXELS).
        while p < count {
            let mut acc = [zero; OUT_VECS];
            for c in 0..inputs {
                unsafe {
                    let xv = vld1q_dup_f32(in_base.add(p * inputs + c));
                    let wp = w_base.add(c * outputs);
                    for (g, a) in acc.iter_mut().enumerate() {
                        let wv = vld1q_f32(wp.add(g * 4));
                        *a = mla(*a, wv, xv);
                    }
                }
            }
            let op = unsafe { out_base.add(p * outputs) };
            let sp = unsafe { skip_base.add(p * outputs) };
            for (g, ((a, &b), &sc)) in acc.into_iter().zip(&bias_v).zip(&scale_v).enumerate() {
                unsafe {
                    let sum = vaddq_f32(a, b);
                    let mask = vcltq_f32(sum, zero);
                    let relu = vbslq_f32(mask, zero, sum);
                    let result = if RESIDUAL {
                        let sk = vld1q_f32(sp.add(g * 4));
                        mla(sk, sc, relu)
                    } else {
                        relu
                    };
                    vst1q_f32(op.add(g * 4), result);
                }
            }
            p += 1;
        }
    }

    #[inline(always)]
    unsafe fn depthwise_pixel<const VECS: usize>(
        in_base: *const f32,
        w_base: *const f32,
        bias_v: &[float32x4_t; VECS],
        side: usize,
        ys: [usize; 3],
        xs: [usize; 3],
        out_ptr: *mut f32,
    ) {
        let channels = VECS * 4;
        let mut acc = *bias_v;
        let mut k = 0usize;
        for y in ys {
            let row = y * side;
            for x in xs {
                let p_ptr = unsafe { in_base.add((row + x) * channels) };
                let kw_ptr = unsafe { w_base.add(k * channels) };
                for (g, a) in acc.iter_mut().enumerate() {
                    unsafe {
                        let val = vld1q_f32(p_ptr.add(g * 4));
                        let wt = vld1q_f32(kw_ptr.add(g * 4));
                        *a = mla(*a, val, wt);
                    }
                }
                k += 1;
            }
        }
        for (g, a) in acc.into_iter().enumerate() {
            unsafe {
                vst1q_f32(out_ptr.add(g * 4), a);
            }
        }
    }

    /// 3x3 depthwise convolution with reflected edges, splitting the interior
    /// from the 1-pixel border.
    ///
    /// Interior pixels are processed 4 horizontally at a time per 4-channel
    /// vector so the 9 kernel weights and bias stay in registers across the
    /// whole row and each horizontal neighbor load is reused instead of loaded
    /// three times.
    ///
    /// # Safety
    ///
    /// Caller guarantees `side >= 2`, `weight.len() == 9 * VECS * 4`,
    /// `bias.len() == VECS * 4`, and `input.len() == out.len() == side * side * VECS * 4`.
    pub(super) unsafe fn depthwise_reflect<const VECS: usize>(
        input: &[f32],
        side: usize,
        weight: &[f32],
        bias: &[f32],
        out: &mut [f32],
    ) {
        let channels = VECS * 4;
        let zero = unsafe { vdupq_n_f32(0.0) };
        let mut bias_v = [zero; VECS];
        for (g, bv) in bias_v.iter_mut().enumerate() {
            *bv = unsafe { vld1q_f32(bias.as_ptr().add(g * 4)) };
        }
        let in_base = input.as_ptr();
        let w_base = weight.as_ptr();
        let out_base = out.as_mut_ptr();
        let row_stride = side * channels;

        let reflect = |at: usize| -> [usize; 3] {
            let before = if at == 0 { 1 } else { at - 1 };
            let after = if at + 1 == side { side - 2 } else { at + 1 };
            [before, at, after]
        };

        // Top row.
        let ys = reflect(0);
        for x in 0..side {
            let out_ptr = unsafe { out_base.add(x * channels) };
            unsafe { depthwise_pixel(in_base, w_base, &bias_v, side, ys, reflect(x), out_ptr) };
        }

        // Interior rows: left border, 4px sliding-window interior, right border.
        for y in 1..side - 1 {
            let row_out = unsafe { out_base.add(y * row_stride) };
            unsafe {
                depthwise_pixel(
                    in_base,
                    w_base,
                    &bias_v,
                    side,
                    [y - 1, y, y + 1],
                    reflect(0),
                    row_out,
                );
            }

            let r0_base = unsafe { in_base.add((y - 1) * row_stride) };
            let r1_base = unsafe { in_base.add(y * row_stride) };
            let r2_base = unsafe { in_base.add((y + 1) * row_stride) };
            let right_edge = side - 1;

            for (g, &bv) in bias_v.iter().enumerate() {
                let off = g * 4;
                let (w0, w1, w2, w3, w4, w5, w6, w7, w8) = unsafe {
                    (
                        vld1q_f32(w_base.add(off)),
                        vld1q_f32(w_base.add(channels + off)),
                        vld1q_f32(w_base.add(2 * channels + off)),
                        vld1q_f32(w_base.add(3 * channels + off)),
                        vld1q_f32(w_base.add(4 * channels + off)),
                        vld1q_f32(w_base.add(5 * channels + off)),
                        vld1q_f32(w_base.add(6 * channels + off)),
                        vld1q_f32(w_base.add(7 * channels + off)),
                        vld1q_f32(w_base.add(8 * channels + off)),
                    )
                };

                let mut x = 1usize;
                while x + 4 <= right_edge {
                    unsafe {
                        let base = (x - 1) * channels + off;
                        let p0 = vld1q_f32(r0_base.add(base));
                        let p1 = vld1q_f32(r0_base.add(base + channels));
                        let p2 = vld1q_f32(r0_base.add(base + 2 * channels));
                        let p3 = vld1q_f32(r0_base.add(base + 3 * channels));
                        let p4 = vld1q_f32(r0_base.add(base + 4 * channels));
                        let p5 = vld1q_f32(r0_base.add(base + 5 * channels));

                        let mut a0 = mla(bv, p0, w0);
                        a0 = mla(a0, p1, w1);
                        a0 = mla(a0, p2, w2);

                        let mut a1 = mla(bv, p1, w0);
                        a1 = mla(a1, p2, w1);
                        a1 = mla(a1, p3, w2);

                        let mut a2 = mla(bv, p2, w0);
                        a2 = mla(a2, p3, w1);
                        a2 = mla(a2, p4, w2);

                        let mut a3 = mla(bv, p3, w0);
                        a3 = mla(a3, p4, w1);
                        a3 = mla(a3, p5, w2);

                        let p0 = vld1q_f32(r1_base.add(base));
                        let p1 = vld1q_f32(r1_base.add(base + channels));
                        let p2 = vld1q_f32(r1_base.add(base + 2 * channels));
                        let p3 = vld1q_f32(r1_base.add(base + 3 * channels));
                        let p4 = vld1q_f32(r1_base.add(base + 4 * channels));
                        let p5 = vld1q_f32(r1_base.add(base + 5 * channels));

                        a0 = mla(a0, p0, w3);
                        a0 = mla(a0, p1, w4);
                        a0 = mla(a0, p2, w5);

                        a1 = mla(a1, p1, w3);
                        a1 = mla(a1, p2, w4);
                        a1 = mla(a1, p3, w5);

                        a2 = mla(a2, p2, w3);
                        a2 = mla(a2, p3, w4);
                        a2 = mla(a2, p4, w5);

                        a3 = mla(a3, p3, w3);
                        a3 = mla(a3, p4, w4);
                        a3 = mla(a3, p5, w5);

                        let p0 = vld1q_f32(r2_base.add(base));
                        let p1 = vld1q_f32(r2_base.add(base + channels));
                        let p2 = vld1q_f32(r2_base.add(base + 2 * channels));
                        let p3 = vld1q_f32(r2_base.add(base + 3 * channels));
                        let p4 = vld1q_f32(r2_base.add(base + 4 * channels));
                        let p5 = vld1q_f32(r2_base.add(base + 5 * channels));

                        a0 = mla(a0, p0, w6);
                        a0 = mla(a0, p1, w7);
                        a0 = mla(a0, p2, w8);

                        a1 = mla(a1, p1, w6);
                        a1 = mla(a1, p2, w7);
                        a1 = mla(a1, p3, w8);

                        a2 = mla(a2, p2, w6);
                        a2 = mla(a2, p3, w7);
                        a2 = mla(a2, p4, w8);

                        a3 = mla(a3, p3, w6);
                        a3 = mla(a3, p4, w7);
                        a3 = mla(a3, p5, w8);

                        let op = row_out.add(x * channels + off);
                        vst1q_f32(op, a0);
                        vst1q_f32(op.add(channels), a1);
                        vst1q_f32(op.add(2 * channels), a2);
                        vst1q_f32(op.add(3 * channels), a3);
                    }
                    x += 4;
                }
                while x < right_edge {
                    unsafe {
                        let base = (x - 1) * channels + off;
                        let mut a = mla(bv, vld1q_f32(r0_base.add(base)), w0);
                        a = mla(a, vld1q_f32(r0_base.add(base + channels)), w1);
                        a = vaddq_f32(
                            a,
                            vmulq_f32(vld1q_f32(r0_base.add(base + 2 * channels)), w2),
                        );
                        a = mla(a, vld1q_f32(r1_base.add(base)), w3);
                        a = mla(a, vld1q_f32(r1_base.add(base + channels)), w4);
                        a = vaddq_f32(
                            a,
                            vmulq_f32(vld1q_f32(r1_base.add(base + 2 * channels)), w5),
                        );
                        a = mla(a, vld1q_f32(r2_base.add(base)), w6);
                        a = mla(a, vld1q_f32(r2_base.add(base + channels)), w7);
                        a = vaddq_f32(
                            a,
                            vmulq_f32(vld1q_f32(r2_base.add(base + 2 * channels)), w8),
                        );
                        vst1q_f32(row_out.add(x * channels + off), a);
                    }
                    x += 1;
                }
            }

            let right_out = unsafe { row_out.add(right_edge * channels) };
            unsafe {
                depthwise_pixel(
                    in_base,
                    w_base,
                    &bias_v,
                    side,
                    [y - 1, y, y + 1],
                    reflect(right_edge),
                    right_out,
                );
            }
        }

        // Bottom row.
        let ys = reflect(side - 1);
        let row_out = unsafe { out_base.add((side - 1) * row_stride) };
        for x in 0..side {
            let out_ptr = unsafe { row_out.add(x * channels) };
            unsafe { depthwise_pixel(in_base, w_base, &bias_v, side, ys, reflect(x), out_ptr) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_match(got: f32, want: f32, label: &str) {
        #[cfg(feature = "fma")]
        {
            let tol = 1e-5 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tol,
                "{label}: got {got} want {want} (diff {})",
                (got - want).abs()
            );
        }
        #[cfg(not(feature = "fma"))]
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{label}: got {got} want {want}"
        );
    }

    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> f32 {
            let mut state = self.0;
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            self.0 = state;
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit - 0.5) * 6.0
        }

        fn vec(&mut self, len: usize) -> Vec<f32> {
            (0..len).map(|_| self.next()).collect()
        }
    }

    #[test]
    fn conv_relu_matches_scalar_bit_for_bit() {
        let mut rng = Stream(0x1357_9bdf_2468_ace0);
        for (inputs, outputs) in [
            (22, 24),
            (49, 16),
            (16, 16),
            (24, 24),
            (16, 24),
            (24, 32),
            (32, 48),
        ] {
            for pixels in [1usize, 2, 3, 4, 5, 7, 8, 9, 16] {
                let x = rng.vec(pixels * inputs);
                let w = rng.vec(inputs * outputs);
                let b = rng.vec(outputs);
                let mut want = vec![0.0; pixels * outputs];
                let mut got = vec![0.0; pixels * outputs];
                conv_relu_scalar(&x, &w, outputs, inputs, &b, &mut want);
                conv_relu(&x, &w, outputs, inputs, &b, &mut got);
                for i in 0..want.len() {
                    assert_match(
                        got[i],
                        want[i],
                        &format!("conv_relu {inputs}->{outputs} px={pixels} idx={i}"),
                    );
                }
            }
        }
    }

    #[test]
    fn conv_relu_residual_matches_scalar_bit_for_bit() {
        let mut rng = Stream(0xdead_beef_cafe_babe);
        for channels in [16usize, 24, 32, 48] {
            for pixels in [1usize, 2, 3, 4, 5, 7, 8, 13] {
                let x = rng.vec(pixels * channels);
                let w = rng.vec(channels * channels);
                let b = rng.vec(channels);
                let skip = rng.vec(pixels * channels);
                let scale = rng.vec(channels);
                let mut want = vec![0.0; pixels * channels];
                let mut got = vec![0.0; pixels * channels];
                conv_relu_residual_scalar(&x, &w, channels, &b, &skip, &scale, &mut want);
                conv_relu_residual(&x, &w, channels, &b, &skip, &scale, &mut got);
                for i in 0..want.len() {
                    assert_match(
                        got[i],
                        want[i],
                        &format!("conv_relu_residual c={channels} px={pixels} idx={i}"),
                    );
                }
            }
        }
    }

    #[test]
    fn depthwise_reflect_matches_scalar_bit_for_bit() {
        let mut rng = Stream(0x0123_4567_89ab_cdef);
        for channels in [16usize, 24, 32, 48] {
            for side in [2usize, 3, 4, 8] {
                let x = rng.vec(side * side * channels);
                let w = rng.vec(9 * channels);
                let b = rng.vec(channels);
                let mut want = vec![0.0; side * side * channels];
                let mut got = vec![0.0; side * side * channels];
                depthwise_reflect_scalar(&x, side, &w, &b, &mut want);
                depthwise_reflect(&x, side, &w, &b, &mut got);
                for i in 0..want.len() {
                    assert_match(
                        got[i],
                        want[i],
                        &format!("depthwise c={channels} side={side} idx={i}"),
                    );
                }
            }
        }
    }

    #[test]
    fn stem_block_matches_scalar() {
        let mut rng = Stream(0xfeed_face_1234_5678);
        let mut bytes = Vec::new();
        for _ in 0..32 {
            bytes.extend_from_slice(&rng.next().to_le_bytes());
        }
        let stem_a = Stem::read(&mut crate::weights::Reader::new("a", &bytes)).expect("a");
        let mut bytes = Vec::new();
        for _ in 0..32 {
            bytes.extend_from_slice(&rng.next().to_le_bytes());
        }
        let stem_b = Stem::read(&mut crate::weights::Reader::new("b", &bytes)).expect("b");

        let assert_close = |a: [f32; 8], b: [f32; 8], label: &str| {
            for i in 0..8 {
                assert!(
                    (a[i] - b[i]).abs() <= 1e-5,
                    "{label}[{i}]: got {} want {}",
                    a[i],
                    b[i]
                );
            }
        };
        let assert_close3 = |a: [f32; 3], b: [f32; 3], label: &str| {
            for i in 0..3 {
                assert!(
                    (a[i] - b[i]).abs() <= 1e-6,
                    "{label}[{i}]: got {} want {}",
                    a[i],
                    b[i]
                );
            }
        };

        for channels in [3usize, 4] {
            // Solid block.
            let mut solid = vec![0u8; 8 * 8 * channels];
            for p in solid.chunks_exact_mut(channels) {
                p[..3].copy_from_slice(&[120, 45, 210]);
                if channels == 4 {
                    p[3] = 77;
                }
            }
            let want = stem_block_scalar(&solid, 8, channels, 2, 1, &stem_a, &stem_b);
            let got = stem_block(&solid, 8, channels, 2, 1, &stem_a, &stem_b);
            assert_eq!(got, want);

            // Pseudo-random non-solid block.
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let frame: Vec<u8> = (0..8 * 8 * channels)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state as u8
                })
                .collect();
            let want = stem_block_scalar(&frame, 8, channels, 3, 2, &stem_a, &stem_b);
            let got = stem_block(&frame, 8, channels, 3, 2, &stem_a, &stem_b);
            assert_eq!(got.solid, want.solid);
            assert_close3(got.mean_rgb, want.mean_rgb, "mean_rgb");
            assert_close3(got.max_d, want.max_d, "max_d");
            assert_close3(got.min_d, want.min_d, "min_d");
            assert_close3(got.quarter_mid, want.quarter_mid, "quarter_mid");
            assert!((got.green_range - want.green_range).abs() <= 1e-6);
            assert_close(got.avx8_max, want.avx8_max, "avx8_max");
            assert_close(got.avx8_mean, want.avx8_mean, "avx8_mean");
            assert_close(got.struct_max, want.struct_max, "struct_max");
        }
    }
}
