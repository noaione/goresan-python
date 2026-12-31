//! SIMD kernels for OGSOX v2 convolutions.
//!
//! Every kernel keeps exact ascending reduction order without fused
//! multiply-add by default so outputs match the scalar loops bit for bit;
//! enabling the `fma` feature switches `ogsox_v2` convs to fused multiply-add.

use crate::math::{dense_transposed, relu_in_place};

use super::backbones::{Stem, StemBlock};
use super::gray::is_low_chroma_scalar;

/// Reduce a row of 4x4 blocks of interleaved RGB/RGBA pixels, dispatching
/// feature detection once per row instead of once per block.
#[allow(clippy::too_many_arguments)]
pub(super) fn stem_row(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
    avx8_stem: &Stem,
    struct_stem: &Stem,
    out: &mut [StemBlock],
) {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        for (i, block) in out.iter_mut().enumerate() {
            // SAFETY: `Page::padded` guarantees each block is in bounds and
            // NEON is part of aarch64.
            *block = unsafe {
                neon::stem_block(
                    pixels,
                    width,
                    channels,
                    x + i * 4,
                    y,
                    avx8_stem,
                    struct_stem,
                )
            };
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if (channels == 3 || channels == 4) && is_x86_feature_detected!("avx2") {
        #[cfg(feature = "fma")]
        if is_x86_feature_detected!("fma") {
            // SAFETY: `Page::padded` guarantees each block is in bounds and
            // AVX2+FMA were detected above.
            unsafe {
                avx2::stem_row_fma(pixels, width, channels, x, y, avx8_stem, struct_stem, out);
            }
            return;
        }
        // SAFETY: `Page::padded` guarantees each block is in bounds and AVX2
        // was detected above.
        unsafe {
            avx2::stem_row(pixels, width, channels, x, y, avx8_stem, struct_stem, out);
        }
        return;
    }
    for (i, block) in out.iter_mut().enumerate() {
        *block = stem_block_scalar(
            pixels,
            width,
            channels,
            x + i * 4,
            y,
            avx8_stem,
            struct_stem,
        );
    }
}

/// Reduce one 4x4 block of interleaved RGB/RGBA pixels.
#[cfg(test)]
fn stem_block(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
    avx8_stem: &Stem,
    struct_stem: &Stem,
) -> StemBlock {
    let mut out = StemBlock::default();
    stem_row(
        pixels,
        width,
        channels,
        x,
        y,
        avx8_stem,
        struct_stem,
        std::slice::from_mut(&mut out),
    );
    out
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
        let [r, g, b] = [
            i16::from(pixel[0]),
            i16::from(pixel[1]),
            i16::from(pixel[2]),
        ];
        [r - g, g - b, r - b]
    };

    let first = block_pixels[0];
    if block_pixels.iter().all(|&pixel| pixel == first) {
        // Margins and flat fills need each stem once, not sixteen times.
        let d = differences(first);
        let avx8 = absolute(avx8_stem, first);
        return StemBlock {
            avx8_max: avx8,
            avx8_mean: avx8,
            struct_max: absolute(struct_stem, first),
            sum_rgb: first.map(|v| u16::from(v) * 16),
            max_d: d,
            min_d: d,
            quarter_mid: d.map(|v| (v * 2).unsigned_abs()),
            solid: Some(first),
            green_range: 0,
        };
    }

    let mut sums = [0u16; 3];
    let mut green = (u8::MAX, u8::MIN);
    let mut quarters = [[(i16::MIN, i16::MAX); 3]; 4];
    let mut block = StemBlock {
        max_d: [i16::MIN; 3],
        min_d: [i16::MAX; 3],
        ..StemBlock::default()
    };
    for (index, &pixel) in block_pixels.iter().enumerate() {
        let quarter = &mut quarters[index / 8 * 2 + index % 4 / 2];
        for ((sum, value), ((max, min), d)) in sums
            .iter_mut()
            .zip(pixel)
            .zip(quarter.iter_mut().zip(differences(pixel)))
        {
            *sum += u16::from(value);
            *max = (*max).max(d);
            *min = (*min).min(d);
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
            block.quarter_mid[i] = block.quarter_mid[i].max((max + min).unsigned_abs());
        }
    }
    block.sum_rgb = sums;
    block.green_range = green.1 - green.0;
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
    #[cfg(target_arch = "x86_64")]
    if (channels == 3 || channels == 4) && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected above and the function checks remaining
        // chunk lengths before every load.
        return unsafe { avx2::is_low_chroma(pixels, channels, max_delta, max_stray) };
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

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        #[cfg(feature = "fma")]
        let has_fma = is_x86_feature_detected!("fma");
        // SAFETY: slice lengths were checked above and AVX2 (and FMA when
        // dispatched) were detected.
        unsafe {
            match outputs {
                16 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<2, 4, false>(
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
                    avx2::conv_relu_batched::<2, 4, false>(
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
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<3, 4, false>(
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
                    avx2::conv_relu_batched::<3, 4, false>(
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
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<4, 2, false>(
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
                    avx2::conv_relu_batched::<4, 2, false>(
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
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<6, 2, false>(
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
                    avx2::conv_relu_batched::<6, 2, false>(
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

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        #[cfg(feature = "fma")]
        let has_fma = is_x86_feature_detected!("fma");
        // SAFETY: slice lengths were checked above and AVX2 (and FMA when
        // dispatched) were detected.
        unsafe {
            match channels {
                16 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<2, 4, true>(
                            input, weight, inputs, bias, skip, scale, out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<2, 4, true>(
                        input, weight, inputs, bias, skip, scale, out,
                    );
                    return;
                }
                24 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<3, 4, true>(
                            input, weight, inputs, bias, skip, scale, out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<3, 4, true>(
                        input, weight, inputs, bias, skip, scale, out,
                    );
                    return;
                }
                32 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<4, 2, true>(
                            input, weight, inputs, bias, skip, scale, out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<4, 2, true>(
                        input, weight, inputs, bias, skip, scale, out,
                    );
                    return;
                }
                48 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<6, 2, true>(
                            input, weight, inputs, bias, skip, scale, out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<6, 2, true>(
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

/// Per-channel maximum and mean over `data` when an AVX2 kernel covers `max.len()`.
#[cfg(target_arch = "x86_64")]
pub(super) fn max_mean(data: &[f32], max: &mut [f32], mean: &mut [f32]) -> bool {
    let channels = max.len();
    if mean.len() != channels || !data.len().is_multiple_of(channels) || data.is_empty() {
        return false;
    }
    if !is_x86_feature_detected!("avx2") {
        return false;
    }
    // SAFETY: slice lengths were verified above and AVX2 was detected.
    unsafe {
        match channels {
            16 => avx2::max_mean::<2>(data, max, mean),
            24 => avx2::max_mean::<3>(data, max, mean),
            32 => avx2::max_mean::<4>(data, max, mean),
            48 => avx2::max_mean::<6>(data, max, mean),
            _ => return false,
        }
    }
    true
}

/// Per-channel population standard deviation over `data` when an AVX2 kernel covers `mean.len()`.
#[cfg(target_arch = "x86_64")]
pub(super) fn deviation(data: &[f32], mean: &[f32], out: &mut [f32]) -> bool {
    let channels = mean.len();
    if out.len() != channels || !data.len().is_multiple_of(channels) || data.is_empty() {
        return false;
    }
    if !is_x86_feature_detected!("avx2") {
        return false;
    }
    // SAFETY: slice lengths were verified above and AVX2 was detected.
    unsafe {
        match channels {
            16 => avx2::deviation::<2>(data, mean, out),
            24 => avx2::deviation::<3>(data, mean, out),
            32 => avx2::deviation::<4>(data, mean, out),
            48 => avx2::deviation::<6>(data, mean, out),
            _ => return false,
        }
    }
    true
}

/// One row of a 3x3 depthwise convolution with reflected edges, for `side >= 2`.
///
/// Used by `ResBlock` to stream each row straight through L1d into the fused
/// pointwise conv + ReLU + residual pass.
///
/// `weight` is stored as `(9, channels)`.
pub(super) fn depthwise_reflect_row(
    input: &[f32],
    side: usize,
    y: usize,
    weight: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    let channels = bias.len();
    assert!(side >= 2 && y < side);
    assert_eq!(weight.len(), 9 * channels);
    assert_eq!(input.len(), side * side * channels);
    assert_eq!(out.len(), side * channels);

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        #[cfg(feature = "fma")]
        let has_fma = is_x86_feature_detected!("fma");
        // SAFETY: slice lengths, `side >= 2`, and `y < side` were checked
        // above, and AVX2 (and FMA when dispatched) were detected.
        unsafe {
            match channels {
                16 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_row_fma::<2>(input, side, y, weight, bias, out);
                        return;
                    }
                    avx2::depthwise_reflect_row::<2>(input, side, y, weight, bias, out);
                    return;
                }
                24 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_row_fma::<3>(input, side, y, weight, bias, out);
                        return;
                    }
                    avx2::depthwise_reflect_row::<3>(input, side, y, weight, bias, out);
                    return;
                }
                32 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_row_fma::<4>(input, side, y, weight, bias, out);
                        return;
                    }
                    avx2::depthwise_reflect_row::<4>(input, side, y, weight, bias, out);
                    return;
                }
                48 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_row_fma::<6>(input, side, y, weight, bias, out);
                        return;
                    }
                    avx2::depthwise_reflect_row::<6>(input, side, y, weight, bias, out);
                    return;
                }
                _ => {}
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice lengths, `side >= 2`, and `y < side` were checked
        // above, and NEON is part of the aarch64 baseline.
        unsafe {
            match channels {
                16 => {
                    neon::depthwise_reflect_row::<4>(input, side, y, weight, bias, out);
                    return;
                }
                24 => {
                    neon::depthwise_reflect_row::<6>(input, side, y, weight, bias, out);
                    return;
                }
                32 => {
                    neon::depthwise_reflect_row::<8>(input, side, y, weight, bias, out);
                    return;
                }
                48 => {
                    neon::depthwise_reflect_row::<12>(input, side, y, weight, bias, out);
                    return;
                }
                _ => {}
            }
        }
    }

    depthwise_reflect_row_scalar(input, side, y, weight, bias, out);
}

/// 3x3 depthwise convolution with reflected edges, for `side >= 2`.
///
/// `weight` is stored as `(9, channels)`.
#[cfg(test)]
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

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        #[cfg(feature = "fma")]
        let has_fma = is_x86_feature_detected!("fma");
        // SAFETY: slice lengths and `side >= 2` were checked above, and AVX2
        // (and FMA when dispatched) were detected.
        unsafe {
            match channels {
                16 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_fma::<2>(input, side, weight, bias, out);
                        return;
                    }
                    avx2::depthwise_reflect::<2>(input, side, weight, bias, out);
                    return;
                }
                24 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_fma::<3>(input, side, weight, bias, out);
                        return;
                    }
                    avx2::depthwise_reflect::<3>(input, side, weight, bias, out);
                    return;
                }
                32 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_fma::<4>(input, side, weight, bias, out);
                        return;
                    }
                    avx2::depthwise_reflect::<4>(input, side, weight, bias, out);
                    return;
                }
                48 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_fma::<6>(input, side, weight, bias, out);
                        return;
                    }
                    avx2::depthwise_reflect::<6>(input, side, weight, bias, out);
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

fn depthwise_reflect_row_scalar(
    input: &[f32],
    side: usize,
    y: usize,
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
    let ys = around(y);
    for (x, out) in out.chunks_exact_mut(channels).enumerate() {
        out.copy_from_slice(bias);
        let mut kernel = weight.chunks_exact(channels);
        for ny in ys {
            for (nx, weights) in around(x).into_iter().zip(&mut kernel) {
                let pixel = &input[(ny * side + nx) * channels..][..channels];
                for ((out, value), weight) in out.iter_mut().zip(pixel).zip(weights) {
                    *out += value * weight;
                }
            }
        }
    }
}

#[cfg(test)]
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
    unsafe fn diff_stats(lo: int16x8_t, hi: int16x8_t) -> (i16, i16, u16) {
        unsafe {
            let max_v = vmaxq_s16(lo, hi);
            let min_v = vminq_s16(lo, hi);
            let max_d = vmaxvq_s16(max_v);
            let min_d = vminvq_s16(min_v);
            // Each quarter occupies four contiguous lanes in `lo` or `hi`.
            let qmax = vpmaxq_s16(lo, hi);
            let qmax = vpmaxq_s16(qmax, qmax);
            let qmin = vpminq_s16(lo, hi);
            let qmin = vpminq_s16(qmin, qmin);
            let mid = vabs_s16(vadd_s16(vget_low_s16(qmax), vget_low_s16(qmin)));
            let quarter_mid = vmaxv_s16(mid) as u16;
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
            let d = [
                i16::from(first[0]) - i16::from(first[1]),
                i16::from(first[1]) - i16::from(first[2]),
                i16::from(first[0]) - i16::from(first[2]),
            ];
            let avx8 = avx8_stem.eval(unit).map(f32::abs);
            let struct_max = struct_stem.eval(unit).map(f32::abs);
            return StemBlock {
                avx8_max: avx8,
                avx8_mean: avx8,
                struct_max,
                sum_rgb: first.map(|v| u16::from(v) * 16),
                max_d: d,
                min_d: d,
                quarter_mid: d.map(|v| (v * 2).unsigned_abs()),
                solid: Some(first),
                green_range: 0,
            };
        }

        let (sum_r, sum_g, sum_b, g_range) = unsafe {
            (
                vaddlvq_u8(rv),
                vaddlvq_u8(gv),
                vaddlvq_u8(bv),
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

            let (mx0, mn0, qm0) = diff_stats(vsubq_s16(r_lo, g_lo), vsubq_s16(r_hi, g_hi));
            let (mx1, mn1, qm1) = diff_stats(vsubq_s16(g_lo, b_lo), vsubq_s16(g_hi, b_hi));
            let (mx2, mn2, qm2) = diff_stats(vsubq_s16(r_lo, b_lo), vsubq_s16(r_hi, b_hi));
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
            avx8_max,
            avx8_mean,
            struct_max,
            sum_rgb: [sum_r, sum_g, sum_b],
            max_d,
            min_d,
            quarter_mid,
            solid: None,
            green_range: g_range,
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

    /// # Safety
    ///
    /// Caller guarantees `side >= 2`, `y < side`, `weight.len() == 9 * VECS * 4`,
    /// `bias.len() == VECS * 4`, `input.len() == side * side * VECS * 4`, and
    /// `out.len() == side * VECS * 4`.
    pub(super) unsafe fn depthwise_reflect_row<const VECS: usize>(
        input: &[f32],
        side: usize,
        y: usize,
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
        let reflect = |at: usize| -> [usize; 3] {
            let before = if at == 0 { 1 } else { at - 1 };
            let after = if at + 1 == side { side - 2 } else { at + 1 };
            [before, at, after]
        };
        let ys = reflect(y);
        for x in 0..side {
            unsafe {
                depthwise_pixel(
                    input.as_ptr(),
                    weight.as_ptr(),
                    &bias_v,
                    side,
                    ys,
                    reflect(x),
                    out.as_mut_ptr().add(x * channels),
                );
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
    #[cfg(test)]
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

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::super::backbones::{Stem, StemBlock};
    use super::is_low_chroma_scalar;

    /// The shuffle that gathers `channel` of sixteen RGB pixels in one 128-bit
    /// lane from that lane's `chunk`-th 16 bytes; other bytes are zeroed.
    const fn rgb_mask(channel: usize, chunk: usize) -> [u8; 16] {
        let mut mask = [0x80u8; 16];
        let mut pixel = 0;
        while pixel < 16 {
            let byte = pixel * 3 + channel;
            if byte / 16 == chunk {
                mask[pixel] = (byte % 16) as u8;
            }
            pixel += 1;
        }
        mask
    }

    const fn both_lanes(mask: [u8; 16]) -> [u8; 32] {
        let mut wide = [0u8; 32];
        let mut i = 0;
        while i < 16 {
            wide[i] = mask[i];
            wide[i + 16] = mask[i];
            i += 1;
        }
        wide
    }

    const RGB_MASKS: [[[u8; 32]; 3]; 3] = {
        let mut masks = [[[0u8; 32]; 3]; 3];
        let mut ch = 0;
        while ch < 3 {
            let mut chunk = 0;
            while chunk < 3 {
                masks[ch][chunk] = both_lanes(rgb_mask(ch, chunk));
                chunk += 1;
            }
            ch += 1;
        }
        masks
    };

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hmax_epi16_128(v: __m128i) -> i16 {
        let v = _mm_max_epi16(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
        let v = _mm_max_epi16(v, _mm_shuffle_epi32::<0b10_11_00_01>(v));
        let v = _mm_max_epi16(v, _mm_shufflelo_epi16::<0b01_00_11_10>(v));
        let v = _mm_max_epi16(v, _mm_shufflelo_epi16::<0b10_11_00_01>(v));
        _mm_extract_epi16::<0>(v) as i16
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hmin_epi16_128(v: __m128i) -> i16 {
        let v = _mm_min_epi16(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
        let v = _mm_min_epi16(v, _mm_shuffle_epi32::<0b10_11_00_01>(v));
        let v = _mm_min_epi16(v, _mm_shufflelo_epi16::<0b01_00_11_10>(v));
        let v = _mm_min_epi16(v, _mm_shufflelo_epi16::<0b10_11_00_01>(v));
        _mm_extract_epi16::<0>(v) as i16
    }

    const UNIT_LUT: [f32; 256] = {
        let mut lut = [0.0f32; 256];
        let mut i = 0;
        while i < 256 {
            lut[i] = (i as f32) * (1.0 / 255.0);
            i += 1;
        }
        lut
    };

    /// Reduce a 2x2-quarter-grouped difference channel (16 pixels as i16) to
    /// `(max, min, quarter_mid)`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn diff_stats(d: __m256i) -> (i16, i16, u16) {
        // Each 2x2 quarter occupies four contiguous i16 lanes (one u64), so
        // quarter max/min already reduce to four identical copies per quarter.
        let qmax = _mm256_max_epi16(d, _mm256_shufflelo_epi16::<0b10_11_00_01>(d));
        let qmax = _mm256_max_epi16(qmax, _mm256_shufflehi_epi16::<0b10_11_00_01>(qmax));
        let qmax = _mm256_max_epi16(qmax, _mm256_shuffle_epi32::<0b10_11_00_01>(qmax));

        let qmin = _mm256_min_epi16(d, _mm256_shufflelo_epi16::<0b10_11_00_01>(d));
        let qmin = _mm256_min_epi16(qmin, _mm256_shufflehi_epi16::<0b10_11_00_01>(qmin));
        let qmin = _mm256_min_epi16(qmin, _mm256_shuffle_epi32::<0b10_11_00_01>(qmin));

        let qmax_4 = _mm_max_epi16(
            _mm256_castsi256_si128(qmax),
            _mm256_extracti128_si256::<1>(qmax),
        );
        let qmin_4 = _mm_min_epi16(
            _mm256_castsi256_si128(qmin),
            _mm256_extracti128_si256::<1>(qmin),
        );
        let max_d = unsafe {
            hmax_epi16_128(_mm_max_epi16(
                qmax_4,
                _mm_shuffle_epi32::<0b01_00_11_10>(qmax_4),
            ))
        };
        let min_d = unsafe {
            hmin_epi16_128(_mm_min_epi16(
                qmin_4,
                _mm_shuffle_epi32::<0b01_00_11_10>(qmin_4),
            ))
        };

        let mid = _mm256_abs_epi16(_mm256_add_epi16(qmax, qmin));
        let mid_4 = _mm_max_epi16(
            _mm256_castsi256_si128(mid),
            _mm256_extracti128_si256::<1>(mid),
        );
        let quarter_mid = unsafe { hmax_epi16_128(mid_4) } as u16;
        (max_d, min_d, quarter_mid)
    }

    macro_rules! define_stem_row {
        ($name:ident, $features:literal, $mla:expr, $split_sum:expr) => {
            /// Reduce a row of 4x4 blocks of interleaved RGB or RGBA pixels.
            ///
            /// Hoists both 3->8 stem weight vectors outside the row loop,
            /// caches consecutive identical solid blocks (common in manga
            /// margins), and evaluates both stems output-parallel with zero
            /// horizontal reductions.
            ///
            /// # Safety
            ///
            /// Caller guarantees the required x86 features, each block in
            /// `out` is inside `pixels` with row width `width`, and `channels`
            /// is 3 or 4.
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $name(
                pixels: &[u8],
                width: usize,
                channels: usize,
                x: usize,
                y: usize,
                avx8_stem: &Stem,
                struct_stem: &Stem,
                out: &mut [StemBlock],
            ) {
                const INV_255: f32 = 1.0 / 255.0;
                let row_bytes = width * channels;
                let row_base = unsafe { pixels.as_ptr().add(y * row_bytes + x * channels) };
                let dst = [(0usize, 4usize), (2, 6), (8, 12), (10, 14)];

                unsafe {
                    let mla = $mla;
                    let ([a_wr, a_wg, a_wb], a_bias) = avx8_stem.weights();
                    let ([s_wr, s_wg, s_wb], s_bias) = struct_stem.weights();
                    let a_wr = _mm256_loadu_ps(a_wr.as_ptr());
                    let a_wg = _mm256_loadu_ps(a_wg.as_ptr());
                    let a_wb = _mm256_loadu_ps(a_wb.as_ptr());
                    let a_bv = _mm256_loadu_ps(a_bias.as_ptr());
                    let s_wr = _mm256_loadu_ps(s_wr.as_ptr());
                    let s_wg = _mm256_loadu_ps(s_wg.as_ptr());
                    let s_wb = _mm256_loadu_ps(s_wb.as_ptr());
                    let s_bv = _mm256_loadu_ps(s_bias.as_ptr());
                    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
                    let inv_16 = _mm256_set1_ps(1.0 / 16.0);
                    let zero = _mm_setzero_si128();
                    let mut last_solid: Option<([u8; 3], StemBlock)> = None;

                    for (col, slot) in out.iter_mut().enumerate() {
                        // Load in 2x2-quarter order for `diff_stats`:
                        // [q0 (0,0)(0,1)(1,0)(1,1), q1 (0,2)(0,3)(1,2)(1,3), q2 ..., q3 ...].
                        let mut r = [0u8; 16];
                        let mut g = [0u8; 16];
                        let mut b = [0u8; 16];
                        let base = row_base.add(col * 4 * channels);
                        for (dy, (q_left, q_right)) in dst.into_iter().enumerate() {
                            let row = base.add(dy * row_bytes);
                            for dx in 0..2 {
                                let p = row.add(dx * channels);
                                r[q_left + dx] = *p;
                                g[q_left + dx] = *p.add(1);
                                b[q_left + dx] = *p.add(2);
                            }
                            for dx in 0..2 {
                                let p = row.add((dx + 2) * channels);
                                r[q_right + dx] = *p;
                                g[q_right + dx] = *p.add(1);
                                b[q_right + dx] = *p.add(2);
                            }
                        }

                        let rv = _mm_loadu_si128(r.as_ptr() as *const __m128i);
                        let gv = _mm_loadu_si128(g.as_ptr() as *const __m128i);
                        let bv = _mm_loadu_si128(b.as_ptr() as *const __m128i);

                        let eq = _mm_and_si128(
                            _mm_and_si128(
                                _mm_cmpeq_epi8(rv, _mm_set1_epi8(r[0] as i8)),
                                _mm_cmpeq_epi8(gv, _mm_set1_epi8(g[0] as i8)),
                            ),
                            _mm_cmpeq_epi8(bv, _mm_set1_epi8(b[0] as i8)),
                        );
                        if _mm_movemask_epi8(eq) == 0xffff {
                            let first = [r[0], g[0], b[0]];
                            if let Some((cached, block)) = last_solid
                                && cached == first
                            {
                                *slot = block;
                                continue;
                            }
                            let unit = first.map(|value| f32::from(value) * INV_255);
                            let d = [
                                i16::from(first[0]) - i16::from(first[1]),
                                i16::from(first[1]) - i16::from(first[2]),
                                i16::from(first[0]) - i16::from(first[2]),
                            ];
                            let avx8 = avx8_stem.eval(unit).map(f32::abs);
                            let struct_max = struct_stem.eval(unit).map(f32::abs);
                            let block = StemBlock {
                                avx8_max: avx8,
                                avx8_mean: avx8,
                                struct_max,
                                sum_rgb: first.map(|v| u16::from(v) * 16),
                                max_d: d,
                                min_d: d,
                                quarter_mid: d.map(|v| (v * 2).unsigned_abs()),
                                solid: Some(first),
                                green_range: 0,
                            };
                            last_solid = Some((first, block));
                            *slot = block;
                            continue;
                        }

                        let sum_u8 = |v: __m128i| -> u16 {
                            let s = _mm_sad_epu8(v, zero);
                            (_mm_extract_epi64::<0>(s) + _mm_extract_epi64::<1>(s)) as u16
                        };
                        let sum_r = sum_u8(rv);
                        let sum_g = sum_u8(gv);
                        let sum_b = sum_u8(bv);

                        let mut gmin = _mm_min_epu8(gv, _mm_shuffle_epi32::<0b01_00_11_10>(gv));
                        gmin = _mm_min_epu8(gmin, _mm_shuffle_epi32::<0b10_11_00_01>(gmin));
                        gmin = _mm_min_epu8(gmin, _mm_srli_epi32::<16>(gmin));
                        gmin = _mm_min_epu8(gmin, _mm_srli_epi16::<8>(gmin));

                        let mut gmax = _mm_max_epu8(gv, _mm_shuffle_epi32::<0b01_00_11_10>(gv));
                        gmax = _mm_max_epu8(gmax, _mm_shuffle_epi32::<0b10_11_00_01>(gmax));
                        gmax = _mm_max_epu8(gmax, _mm_srli_epi32::<16>(gmax));
                        gmax = _mm_max_epu8(gmax, _mm_srli_epi16::<8>(gmax));
                        let g_range =
                            (_mm_extract_epi8::<0>(gmax) - _mm_extract_epi8::<0>(gmin)) as u8;

                        let r16 = _mm256_cvtepu8_epi16(rv);
                        let g16 = _mm256_cvtepu8_epi16(gv);
                        let b16 = _mm256_cvtepu8_epi16(bv);
                        let (mx0, mn0, qm0) = diff_stats(_mm256_sub_epi16(r16, g16));
                        let (mx1, mn1, qm1) = diff_stats(_mm256_sub_epi16(g16, b16));
                        let (mx2, mn2, qm2) = diff_stats(_mm256_sub_epi16(r16, b16));

                        let mut a_max = _mm256_setzero_ps();
                        let mut a_sum0 = _mm256_setzero_ps();
                        let mut a_sum1 = _mm256_setzero_ps();
                        let mut s_max = _mm256_setzero_ps();

                        // Row-major order matches `stem_block_scalar` bit for
                        // bit when `fma` is disabled. With `fma` enabled, two
                        // independent sum chains hide the add latency.
                        const ROW_ORDER: [usize; 16] =
                            [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];
                        for (step, idx) in ROW_ORDER.into_iter().enumerate() {
                            let rf = _mm256_broadcast_ss(&UNIT_LUT[usize::from(r[idx])]);
                            let gf = _mm256_broadcast_ss(&UNIT_LUT[usize::from(g[idx])]);
                            let bf = _mm256_broadcast_ss(&UNIT_LUT[usize::from(b[idx])]);
                            let av = _mm256_and_ps(
                                mla(mla(mla(a_bv, rf, a_wr), gf, a_wg), bf, a_wb),
                                abs_mask,
                            );
                            let sv = _mm256_and_ps(
                                mla(mla(mla(s_bv, rf, s_wr), gf, s_wg), bf, s_wb),
                                abs_mask,
                            );
                            a_max = _mm256_max_ps(a_max, av);
                            if $split_sum && (step & 1) == 1 {
                                a_sum1 = _mm256_add_ps(a_sum1, av);
                            } else {
                                a_sum0 = _mm256_add_ps(a_sum0, av);
                            }
                            s_max = _mm256_max_ps(s_max, sv);
                        }
                        let a_sum = if $split_sum {
                            _mm256_add_ps(a_sum0, a_sum1)
                        } else {
                            a_sum0
                        };

                        let mut avx8_max = [0.0f32; 8];
                        let mut avx8_mean = [0.0f32; 8];
                        let mut struct_max = [0.0f32; 8];
                        _mm256_storeu_ps(avx8_max.as_mut_ptr(), a_max);
                        _mm256_storeu_ps(avx8_mean.as_mut_ptr(), _mm256_mul_ps(a_sum, inv_16));
                        _mm256_storeu_ps(struct_max.as_mut_ptr(), s_max);

                        *slot = StemBlock {
                            avx8_max,
                            avx8_mean,
                            struct_max,
                            sum_rgb: [sum_r, sum_g, sum_b],
                            max_d: [mx0, mx1, mx2],
                            min_d: [mn0, mn1, mn2],
                            quarter_mid: [qm0, qm1, qm2],
                            solid: None,
                            green_range: g_range,
                        };
                    }
                }
            }
        };
    }

    define_stem_row!(
        stem_row,
        "avx2",
        |acc, a, b| _mm256_add_ps(acc, _mm256_mul_ps(a, b)),
        false
    );
    #[cfg(feature = "fma")]
    define_stem_row!(
        stem_row_fma,
        "avx2,fma",
        |acc, a, b| _mm256_fmadd_ps(a, b, acc),
        true
    );

    /// Check 32 pixels per iteration; only count lanes when a violation occurs.
    ///
    /// # Safety
    ///
    /// Caller guarantees AVX2 and `channels` is 3 or 4.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn is_low_chroma(
        pixels: &[u8],
        channels: usize,
        max_delta: u8,
        max_stray: usize,
    ) -> bool {
        unsafe {
            let threshold = _mm256_set1_epi8(max_delta as i8);
            let zero = _mm256_setzero_si256();
            let chunk_bytes = 32 * channels;
            let mut ptr = pixels.as_ptr();
            let mut remaining = pixels.len();
            let mut strays = 0usize;

            if channels == 4 {
                let mask_b = _mm256_set1_epi32(0xff);
                let thresh_d = _mm256_set1_epi32(i32::from(max_delta));
                while remaining >= chunk_bytes {
                    let mut any = zero;
                    let mut exceeds = [zero; 4];
                    for (i, slot) in exceeds.iter_mut().enumerate() {
                        let v = _mm256_loadu_si256(ptr.add(i * 32) as *const __m256i);
                        let r = _mm256_and_si256(v, mask_b);
                        let g = _mm256_and_si256(_mm256_srli_epi32::<8>(v), mask_b);
                        let b = _mm256_and_si256(_mm256_srli_epi32::<16>(v), mask_b);
                        let drg = _mm256_or_si256(_mm256_subs_epu8(r, g), _mm256_subs_epu8(g, r));
                        let dbg = _mm256_or_si256(_mm256_subs_epu8(b, g), _mm256_subs_epu8(g, b));
                        let ex = _mm256_subs_epu8(_mm256_max_epu8(drg, dbg), thresh_d);
                        *slot = ex;
                        any = _mm256_or_si256(any, ex);
                    }
                    if _mm256_testz_si256(any, any) == 0 {
                        let mut count = 0usize;
                        for ex in exceeds {
                            let eq0 = _mm256_cmpeq_epi8(ex, zero);
                            let mask = !(_mm256_movemask_epi8(eq0) as u32) & 0x1111_1111;
                            count += mask.count_ones() as usize;
                        }
                        strays = strays.saturating_add(count);
                        if strays > max_stray {
                            return false;
                        }
                    }
                    ptr = ptr.add(chunk_bytes);
                    remaining -= chunk_bytes;
                }
            } else {
                let load_m = |ch: usize, chunk: usize| {
                    _mm256_loadu_si256(RGB_MASKS[ch][chunk].as_ptr() as *const __m256i)
                };
                let (r0, r1, r2) = (load_m(0, 0), load_m(0, 1), load_m(0, 2));
                let (g0, g1, g2) = (load_m(1, 0), load_m(1, 1), load_m(1, 2));
                let (b0, b1, b2) = (load_m(2, 0), load_m(2, 1), load_m(2, 2));
                let pair = |lo: *const u8, hi: *const u8| {
                    _mm256_set_m128i(
                        _mm_loadu_si128(hi as *const __m128i),
                        _mm_loadu_si128(lo as *const __m128i),
                    )
                };
                let gather = |c0, c1, c2, m0, m1, m2| {
                    _mm256_or_si256(
                        _mm256_or_si256(_mm256_shuffle_epi8(c0, m0), _mm256_shuffle_epi8(c1, m1)),
                        _mm256_shuffle_epi8(c2, m2),
                    )
                };
                while remaining >= chunk_bytes {
                    let c0 = pair(ptr, ptr.add(48));
                    let c1 = pair(ptr.add(16), ptr.add(64));
                    let c2 = pair(ptr.add(32), ptr.add(80));
                    let r = gather(c0, c1, c2, r0, r1, r2);
                    let g = gather(c0, c1, c2, g0, g1, g2);
                    let b = gather(c0, c1, c2, b0, b1, b2);
                    let drg = _mm256_or_si256(_mm256_subs_epu8(r, g), _mm256_subs_epu8(g, r));
                    let dbg = _mm256_or_si256(_mm256_subs_epu8(b, g), _mm256_subs_epu8(g, b));
                    let ex = _mm256_subs_epu8(_mm256_max_epu8(drg, dbg), threshold);
                    if _mm256_testz_si256(ex, ex) == 0 {
                        let eq0 = _mm256_cmpeq_epi8(ex, zero);
                        let count = (!(_mm256_movemask_epi8(eq0) as u32)).count_ones() as usize;
                        strays = strays.saturating_add(count);
                        if strays > max_stray {
                            return false;
                        }
                    }
                    ptr = ptr.add(chunk_bytes);
                    remaining -= chunk_bytes;
                }
            }

            let tail = std::slice::from_raw_parts(ptr, remaining);
            is_low_chroma_scalar(tail, channels, max_delta, max_stray - strays)
        }
    }

    macro_rules! define_conv_relu_batched {
        ($name:ident, $features:literal, $mla:expr) => {
            /// Compute `PIXELS` positions and `OUT_VECS * 8` output channels
            /// per step, keeping `PIXELS * OUT_VECS` accumulators in registers.
            ///
            /// # Safety
            ///
            /// Caller guarantees the required x86 features, and:
            /// - `weight.len() == inputs * OUT_VECS * 8`
            /// - `bias.len() == OUT_VECS * 8`
            /// - `input.len() == count * inputs`, `out.len() == count * OUT_VECS * 8`
            /// - if `RESIDUAL`, `skip.len() == out.len()` and `scale.len() == OUT_VECS * 8`.
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $name<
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
                unsafe {
                    let outputs = OUT_VECS * 8;
                    let count = out.len() / outputs;
                    let mla = $mla;

                    let mut p = 0usize;
                    let w_base = weight.as_ptr();
                    let in_base = input.as_ptr();
                    let out_base = out.as_mut_ptr();
                    let skip_base = skip.as_ptr();

                    while p + PIXELS <= count {
                        let mut acc = [[_mm256_setzero_ps(); OUT_VECS]; PIXELS];
                        for c in 0..inputs {
                            let wp = w_base.add(c * outputs);
                            for g in 0..OUT_VECS {
                                // Keep one weight vector live at a time so
                                // `OUT_VECS = 3, PIXELS = 4` (12 acc + 1 w +
                                // 1 x = 14 regs) never spills on AVX2.
                                let wv = _mm256_loadu_ps(wp.add(g * 8));
                                for (px, row) in acc.iter_mut().enumerate() {
                                    let xv =
                                        _mm256_broadcast_ss(&*in_base.add((p + px) * inputs + c));
                                    row[g] = mla(row[g], wv, xv);
                                }
                            }
                        }
                        let zero = _mm256_setzero_ps();
                        for (px, row) in acc.into_iter().enumerate() {
                            let op = out_base.add((p + px) * outputs);
                            let sp = skip_base.add((p + px) * outputs);
                            for (g, a) in row.into_iter().enumerate() {
                                let b = _mm256_loadu_ps(bias.as_ptr().add(g * 8));
                                let sum = _mm256_add_ps(a, b);
                                // Matches scalar `if value < 0.0 { 0.0 } else { value }`
                                // bit for bit, including -0.0 and NaN.
                                let mask = _mm256_cmp_ps::<_CMP_LT_OQ>(sum, zero);
                                let relu = _mm256_blendv_ps(sum, zero, mask);
                                let result = if RESIDUAL {
                                    let sk = _mm256_loadu_ps(sp.add(g * 8));
                                    let sc = _mm256_loadu_ps(scale.as_ptr().add(g * 8));
                                    mla(sk, sc, relu)
                                } else {
                                    relu
                                };
                                _mm256_storeu_ps(op.add(g * 8), result);
                            }
                        }
                        p += PIXELS;
                    }

                    // Remaining pixels (< PIXELS).
                    while p < count {
                        let mut acc = [_mm256_setzero_ps(); OUT_VECS];
                        for c in 0..inputs {
                            let xv = _mm256_broadcast_ss(&*in_base.add(p * inputs + c));
                            let wp = w_base.add(c * outputs);
                            for (g, a) in acc.iter_mut().enumerate() {
                                let wv = _mm256_loadu_ps(wp.add(g * 8));
                                *a = mla(*a, wv, xv);
                            }
                        }
                        let zero = _mm256_setzero_ps();
                        let op = out_base.add(p * outputs);
                        let sp = skip_base.add(p * outputs);
                        for (g, a) in acc.into_iter().enumerate() {
                            let b = _mm256_loadu_ps(bias.as_ptr().add(g * 8));
                            let sum = _mm256_add_ps(a, b);
                            let mask = _mm256_cmp_ps::<_CMP_LT_OQ>(sum, zero);
                            let relu = _mm256_blendv_ps(sum, zero, mask);
                            let result = if RESIDUAL {
                                let sk = _mm256_loadu_ps(sp.add(g * 8));
                                let sc = _mm256_loadu_ps(scale.as_ptr().add(g * 8));
                                mla(sk, sc, relu)
                            } else {
                                relu
                            };
                            _mm256_storeu_ps(op.add(g * 8), result);
                        }
                        p += 1;
                    }
                }
            }
        };
    }

    define_conv_relu_batched!(conv_relu_batched, "avx2", |acc, a, b| {
        _mm256_add_ps(acc, _mm256_mul_ps(a, b))
    });
    #[cfg(feature = "fma")]
    define_conv_relu_batched!(conv_relu_batched_fma, "avx2,fma", |acc, a, b| {
        _mm256_fmadd_ps(a, b, acc)
    });

    macro_rules! define_depthwise_reflect_row {
        ($name:ident, $features:literal, $mla:expr) => {
            /// One row of a 3x3 depthwise convolution with reflected edges.
            ///
            /// Processes interior pixels 4 horizontally at a time per 8-channel
            /// vector, streaming one pixel load at a time so live registers
            /// stay at 15/16 (zero stack spills on AVX2).
            ///
            /// # Safety
            ///
            /// Caller guarantees the required x86 features, `side >= 2`,
            /// `y < side`, `weight.len() == 9 * VECS * 8`,
            /// `bias.len() == VECS * 8`, `input.len() == side * side * VECS * 8`,
            /// and `out.len() == side * VECS * 8`.
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $name<const VECS: usize>(
                input: &[f32],
                side: usize,
                y: usize,
                weight: &[f32],
                bias: &[f32],
                out: &mut [f32],
            ) {
                unsafe {
                    let channels = VECS * 8;
                    let zero = _mm256_setzero_ps();
                    let mla = $mla;
                    let mut bias_v = [zero; VECS];
                    for (g, bv) in bias_v.iter_mut().enumerate() {
                        *bv = _mm256_loadu_ps(bias.as_ptr().add(g * 8));
                    }
                    let in_base = input.as_ptr();
                    let w_base = weight.as_ptr();
                    let row_out = out.as_mut_ptr();
                    let row_stride = side * channels;

                    let reflect = |at: usize| -> [usize; 3] {
                        let before = if at == 0 { 1 } else { at - 1 };
                        let after = if at + 1 == side { side - 2 } else { at + 1 };
                        [before, at, after]
                    };

                    let ys = reflect(y);
                    let pixel = |xs: [usize; 3], out_ptr: *mut f32| {
                        let mut acc = bias_v;
                        let mut k = 0usize;
                        for ny in ys {
                            let row = ny * side;
                            for nx in xs {
                                let p_ptr = in_base.add((row + nx) * channels);
                                let kw_ptr = w_base.add(k * channels);
                                for (g, a) in acc.iter_mut().enumerate() {
                                    let val = _mm256_loadu_ps(p_ptr.add(g * 8));
                                    let wt = _mm256_loadu_ps(kw_ptr.add(g * 8));
                                    *a = mla(*a, val, wt);
                                }
                                k += 1;
                            }
                        }
                        for (g, a) in acc.into_iter().enumerate() {
                            _mm256_storeu_ps(out_ptr.add(g * 8), a);
                        }
                    };

                    if y == 0 || y + 1 == side {
                        for x in 0..side {
                            pixel(reflect(x), row_out.add(x * channels));
                        }
                        return;
                    }

                    pixel(reflect(0), row_out);
                    let r0_base = in_base.add((y - 1) * row_stride);
                    let r1_base = in_base.add(y * row_stride);
                    let r2_base = in_base.add((y + 1) * row_stride);
                    let right_edge = side - 1;

                    for (g, &bv) in bias_v.iter().enumerate() {
                        let off = g * 8;
                        let w0 = _mm256_loadu_ps(w_base.add(off));
                        let w1 = _mm256_loadu_ps(w_base.add(channels + off));
                        let w2 = _mm256_loadu_ps(w_base.add(2 * channels + off));
                        let w3 = _mm256_loadu_ps(w_base.add(3 * channels + off));
                        let w4 = _mm256_loadu_ps(w_base.add(4 * channels + off));
                        let w5 = _mm256_loadu_ps(w_base.add(5 * channels + off));
                        let w6 = _mm256_loadu_ps(w_base.add(6 * channels + off));
                        let w7 = _mm256_loadu_ps(w_base.add(7 * channels + off));
                        let w8 = _mm256_loadu_ps(w_base.add(8 * channels + off));

                        let mut x = 1usize;
                        while x + 4 <= right_edge {
                            let base = (x - 1) * channels + off;

                            let p = _mm256_loadu_ps(r0_base.add(base));
                            let mut a0 = mla(bv, p, w0);
                            let p = _mm256_loadu_ps(r0_base.add(base + channels));
                            a0 = mla(a0, p, w1);
                            let mut a1 = mla(bv, p, w0);
                            let p = _mm256_loadu_ps(r0_base.add(base + 2 * channels));
                            a0 = mla(a0, p, w2);
                            a1 = mla(a1, p, w1);
                            let mut a2 = mla(bv, p, w0);
                            let p = _mm256_loadu_ps(r0_base.add(base + 3 * channels));
                            a1 = mla(a1, p, w2);
                            a2 = mla(a2, p, w1);
                            let mut a3 = mla(bv, p, w0);
                            let p = _mm256_loadu_ps(r0_base.add(base + 4 * channels));
                            a2 = mla(a2, p, w2);
                            a3 = mla(a3, p, w1);
                            let p = _mm256_loadu_ps(r0_base.add(base + 5 * channels));
                            a3 = mla(a3, p, w2);

                            let p = _mm256_loadu_ps(r1_base.add(base));
                            a0 = mla(a0, p, w3);
                            let p = _mm256_loadu_ps(r1_base.add(base + channels));
                            a0 = mla(a0, p, w4);
                            a1 = mla(a1, p, w3);
                            let p = _mm256_loadu_ps(r1_base.add(base + 2 * channels));
                            a0 = mla(a0, p, w5);
                            a1 = mla(a1, p, w4);
                            a2 = mla(a2, p, w3);
                            let p = _mm256_loadu_ps(r1_base.add(base + 3 * channels));
                            a1 = mla(a1, p, w5);
                            a2 = mla(a2, p, w4);
                            a3 = mla(a3, p, w3);
                            let p = _mm256_loadu_ps(r1_base.add(base + 4 * channels));
                            a2 = mla(a2, p, w5);
                            a3 = mla(a3, p, w4);
                            let p = _mm256_loadu_ps(r1_base.add(base + 5 * channels));
                            a3 = mla(a3, p, w5);

                            let p = _mm256_loadu_ps(r2_base.add(base));
                            a0 = mla(a0, p, w6);
                            let p = _mm256_loadu_ps(r2_base.add(base + channels));
                            a0 = mla(a0, p, w7);
                            a1 = mla(a1, p, w6);
                            let p = _mm256_loadu_ps(r2_base.add(base + 2 * channels));
                            a0 = mla(a0, p, w8);
                            a1 = mla(a1, p, w7);
                            a2 = mla(a2, p, w6);
                            let p = _mm256_loadu_ps(r2_base.add(base + 3 * channels));
                            a1 = mla(a1, p, w8);
                            a2 = mla(a2, p, w7);
                            a3 = mla(a3, p, w6);
                            let p = _mm256_loadu_ps(r2_base.add(base + 4 * channels));
                            a2 = mla(a2, p, w8);
                            a3 = mla(a3, p, w7);
                            let p = _mm256_loadu_ps(r2_base.add(base + 5 * channels));
                            a3 = mla(a3, p, w8);

                            let op = row_out.add(x * channels + off);
                            _mm256_storeu_ps(op, a0);
                            _mm256_storeu_ps(op.add(channels), a1);
                            _mm256_storeu_ps(op.add(2 * channels), a2);
                            _mm256_storeu_ps(op.add(3 * channels), a3);
                            x += 4;
                        }
                        while x < right_edge {
                            let base = (x - 1) * channels + off;
                            let mut a = mla(bv, _mm256_loadu_ps(r0_base.add(base)), w0);
                            a = mla(a, _mm256_loadu_ps(r0_base.add(base + channels)), w1);
                            a = mla(a, _mm256_loadu_ps(r0_base.add(base + 2 * channels)), w2);
                            a = mla(a, _mm256_loadu_ps(r1_base.add(base)), w3);
                            a = mla(a, _mm256_loadu_ps(r1_base.add(base + channels)), w4);
                            a = mla(a, _mm256_loadu_ps(r1_base.add(base + 2 * channels)), w5);
                            a = mla(a, _mm256_loadu_ps(r2_base.add(base)), w6);
                            a = mla(a, _mm256_loadu_ps(r2_base.add(base + channels)), w7);
                            a = mla(a, _mm256_loadu_ps(r2_base.add(base + 2 * channels)), w8);
                            _mm256_storeu_ps(row_out.add(x * channels + off), a);
                            x += 1;
                        }
                    }

                    pixel(reflect(right_edge), row_out.add(right_edge * channels));
                }
            }
        };
    }

    define_depthwise_reflect_row!(depthwise_reflect_row, "avx2", |acc, a, b| {
        _mm256_add_ps(acc, _mm256_mul_ps(a, b))
    });
    #[cfg(feature = "fma")]
    define_depthwise_reflect_row!(depthwise_reflect_row_fma, "avx2,fma", |acc, a, b| {
        _mm256_fmadd_ps(a, b, acc)
    });

    macro_rules! define_depthwise_reflect {
        ($name:ident, $features:literal, $mla:expr) => {
            /// 3x3 depthwise convolution with reflected edges, splitting the
            /// interior from the 1-pixel border.
            ///
            /// Interior pixels are processed 4 horizontally at a time per
            /// 8-channel vector so the 9 kernel weights stay in registers
            /// across the row and each horizontal neighbor load is reused.
            ///
            /// # Safety
            ///
            /// Caller guarantees the required x86 features, `side >= 2`,
            /// `weight.len() == 9 * VECS * 8`, `bias.len() == VECS * 8`, and
            /// `input.len() == out.len() == side * side * VECS * 8`.
            #[cfg(test)]
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $name<const VECS: usize>(
                input: &[f32],
                side: usize,
                weight: &[f32],
                bias: &[f32],
                out: &mut [f32],
            ) {
                unsafe {
                    let channels = VECS * 8;
                    let zero = _mm256_setzero_ps();
                    let mla = $mla;
                    let mut bias_v = [zero; VECS];
                    for (g, bv) in bias_v.iter_mut().enumerate() {
                        *bv = _mm256_loadu_ps(bias.as_ptr().add(g * 8));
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

                    let pixel = |ys: [usize; 3], xs: [usize; 3], out_ptr: *mut f32| {
                        let mut acc = bias_v;
                        let mut k = 0usize;
                        for y in ys {
                            let row = y * side;
                            for x in xs {
                                let p_ptr = in_base.add((row + x) * channels);
                                let kw_ptr = w_base.add(k * channels);
                                for (g, a) in acc.iter_mut().enumerate() {
                                    let val = _mm256_loadu_ps(p_ptr.add(g * 8));
                                    let wt = _mm256_loadu_ps(kw_ptr.add(g * 8));
                                    *a = mla(*a, val, wt);
                                }
                                k += 1;
                            }
                        }
                        for (g, a) in acc.into_iter().enumerate() {
                            _mm256_storeu_ps(out_ptr.add(g * 8), a);
                        }
                    };

                    // Top row.
                    let ys = reflect(0);
                    for x in 0..side {
                        pixel(ys, reflect(x), out_base.add(x * channels));
                    }

                    // Interior rows: left border, 4px sliding-window interior, right border.
                    for y in 1..side - 1 {
                        let row_out = out_base.add(y * row_stride);
                        pixel([y - 1, y, y + 1], reflect(0), row_out);

                        let r0_base = in_base.add((y - 1) * row_stride);
                        let r1_base = in_base.add(y * row_stride);
                        let r2_base = in_base.add((y + 1) * row_stride);
                        let right_edge = side - 1;

                        for (g, &bv) in bias_v.iter().enumerate() {
                            let off = g * 8;
                            let w0 = _mm256_loadu_ps(w_base.add(off));
                            let w1 = _mm256_loadu_ps(w_base.add(channels + off));
                            let w2 = _mm256_loadu_ps(w_base.add(2 * channels + off));
                            let w3 = _mm256_loadu_ps(w_base.add(3 * channels + off));
                            let w4 = _mm256_loadu_ps(w_base.add(4 * channels + off));
                            let w5 = _mm256_loadu_ps(w_base.add(5 * channels + off));
                            let w6 = _mm256_loadu_ps(w_base.add(6 * channels + off));
                            let w7 = _mm256_loadu_ps(w_base.add(7 * channels + off));
                            let w8 = _mm256_loadu_ps(w_base.add(8 * channels + off));

                            let mut x = 1usize;
                            while x + 4 <= right_edge {
                                // Stream one pixel load at a time so live
                                // registers stay at 9w + 1b + 4acc + 1p = 15/16
                                // (zero stack spills on AVX2).
                                let base = (x - 1) * channels + off;

                                let p = _mm256_loadu_ps(r0_base.add(base));
                                let mut a0 = mla(bv, p, w0);
                                let p = _mm256_loadu_ps(r0_base.add(base + channels));
                                a0 = mla(a0, p, w1);
                                let mut a1 = mla(bv, p, w0);
                                let p = _mm256_loadu_ps(r0_base.add(base + 2 * channels));
                                a0 = mla(a0, p, w2);
                                a1 = mla(a1, p, w1);
                                let mut a2 = mla(bv, p, w0);
                                let p = _mm256_loadu_ps(r0_base.add(base + 3 * channels));
                                a1 = mla(a1, p, w2);
                                a2 = mla(a2, p, w1);
                                let mut a3 = mla(bv, p, w0);
                                let p = _mm256_loadu_ps(r0_base.add(base + 4 * channels));
                                a2 = mla(a2, p, w2);
                                a3 = mla(a3, p, w1);
                                let p = _mm256_loadu_ps(r0_base.add(base + 5 * channels));
                                a3 = mla(a3, p, w2);

                                let p = _mm256_loadu_ps(r1_base.add(base));
                                a0 = mla(a0, p, w3);
                                let p = _mm256_loadu_ps(r1_base.add(base + channels));
                                a0 = mla(a0, p, w4);
                                a1 = mla(a1, p, w3);
                                let p = _mm256_loadu_ps(r1_base.add(base + 2 * channels));
                                a0 = mla(a0, p, w5);
                                a1 = mla(a1, p, w4);
                                a2 = mla(a2, p, w3);
                                let p = _mm256_loadu_ps(r1_base.add(base + 3 * channels));
                                a1 = mla(a1, p, w5);
                                a2 = mla(a2, p, w4);
                                a3 = mla(a3, p, w3);
                                let p = _mm256_loadu_ps(r1_base.add(base + 4 * channels));
                                a2 = mla(a2, p, w5);
                                a3 = mla(a3, p, w4);
                                let p = _mm256_loadu_ps(r1_base.add(base + 5 * channels));
                                a3 = mla(a3, p, w5);

                                let p = _mm256_loadu_ps(r2_base.add(base));
                                a0 = mla(a0, p, w6);
                                let p = _mm256_loadu_ps(r2_base.add(base + channels));
                                a0 = mla(a0, p, w7);
                                a1 = mla(a1, p, w6);
                                let p = _mm256_loadu_ps(r2_base.add(base + 2 * channels));
                                a0 = mla(a0, p, w8);
                                a1 = mla(a1, p, w7);
                                a2 = mla(a2, p, w6);
                                let p = _mm256_loadu_ps(r2_base.add(base + 3 * channels));
                                a1 = mla(a1, p, w8);
                                a2 = mla(a2, p, w7);
                                a3 = mla(a3, p, w6);
                                let p = _mm256_loadu_ps(r2_base.add(base + 4 * channels));
                                a2 = mla(a2, p, w8);
                                a3 = mla(a3, p, w7);
                                let p = _mm256_loadu_ps(r2_base.add(base + 5 * channels));
                                a3 = mla(a3, p, w8);

                                let op = row_out.add(x * channels + off);
                                _mm256_storeu_ps(op, a0);
                                _mm256_storeu_ps(op.add(channels), a1);
                                _mm256_storeu_ps(op.add(2 * channels), a2);
                                _mm256_storeu_ps(op.add(3 * channels), a3);
                                x += 4;
                            }
                            while x < right_edge {
                                let base = (x - 1) * channels + off;
                                let mut a = mla(bv, _mm256_loadu_ps(r0_base.add(base)), w0);
                                a = mla(a, _mm256_loadu_ps(r0_base.add(base + channels)), w1);
                                a = mla(a, _mm256_loadu_ps(r0_base.add(base + 2 * channels)), w2);
                                a = mla(a, _mm256_loadu_ps(r1_base.add(base)), w3);
                                a = mla(a, _mm256_loadu_ps(r1_base.add(base + channels)), w4);
                                a = mla(a, _mm256_loadu_ps(r1_base.add(base + 2 * channels)), w5);
                                a = mla(a, _mm256_loadu_ps(r2_base.add(base)), w6);
                                a = mla(a, _mm256_loadu_ps(r2_base.add(base + channels)), w7);
                                a = mla(a, _mm256_loadu_ps(r2_base.add(base + 2 * channels)), w8);
                                _mm256_storeu_ps(row_out.add(x * channels + off), a);
                                x += 1;
                            }
                        }

                        pixel(
                            [y - 1, y, y + 1],
                            reflect(right_edge),
                            row_out.add(right_edge * channels),
                        );
                    }

                    // Bottom row.
                    let ys = reflect(side - 1);
                    let row_out = out_base.add((side - 1) * row_stride);
                    for x in 0..side {
                        pixel(ys, reflect(x), row_out.add(x * channels));
                    }
                }
            }
        };
    }

    define_depthwise_reflect!(depthwise_reflect, "avx2", |acc, a, b| {
        _mm256_add_ps(acc, _mm256_mul_ps(a, b))
    });
    #[cfg(feature = "fma")]
    define_depthwise_reflect!(depthwise_reflect_fma, "avx2,fma", |acc, a, b| {
        _mm256_fmadd_ps(a, b, acc)
    });

    /// Per-channel maximum and mean over `data` in ascending pixel order.
    ///
    /// # Safety
    ///
    /// Caller guarantees AVX2, `max.len() == mean.len() == VECS * 8`,
    /// `data.len() > 0`, and `data.len()` is a multiple of `VECS * 8`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn max_mean<const VECS: usize>(
        data: &[f32],
        max: &mut [f32],
        mean: &mut [f32],
    ) {
        let channels = VECS * 8;
        let pixels = data.len() / channels;
        let mut max_v = [_mm256_set1_ps(f32::NEG_INFINITY); VECS];
        let mut sum_v = [_mm256_setzero_ps(); VECS];
        let mut ptr = data.as_ptr();
        for _ in 0..pixels {
            for g in 0..VECS {
                // SAFETY: caller verified `data.len() == pixels * channels`.
                let v = unsafe { _mm256_loadu_ps(ptr.add(g * 8)) };
                // Matches `max_v[g].max(v)` for finite values while preserving
                // exact ascending sum order in `sum_v`.
                max_v[g] = _mm256_max_ps(v, max_v[g]);
                sum_v[g] = _mm256_add_ps(sum_v[g], v);
            }
            ptr = unsafe { ptr.add(channels) };
        }
        let count_v = _mm256_set1_ps(pixels as f32);
        for g in 0..VECS {
            unsafe {
                _mm256_storeu_ps(max.as_mut_ptr().add(g * 8), max_v[g]);
                _mm256_storeu_ps(
                    mean.as_mut_ptr().add(g * 8),
                    _mm256_div_ps(sum_v[g], count_v),
                );
            }
        }
    }

    /// Per-channel population standard deviation over `data` in ascending pixel order.
    ///
    /// # Safety
    ///
    /// Caller guarantees AVX2, `mean.len() == out.len() == VECS * 8`,
    /// `data.len() > 0`, and `data.len()` is a multiple of `VECS * 8`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn deviation<const VECS: usize>(data: &[f32], mean: &[f32], out: &mut [f32]) {
        let channels = VECS * 8;
        let pixels = data.len() / channels;
        let mut mean_v = [_mm256_setzero_ps(); VECS];
        for (g, mv) in mean_v.iter_mut().enumerate() {
            *mv = unsafe { _mm256_loadu_ps(mean.as_ptr().add(g * 8)) };
        }
        let mut sum_v = [_mm256_setzero_ps(); VECS];
        let mut ptr = data.as_ptr();
        for _ in 0..pixels {
            for g in 0..VECS {
                let d = _mm256_sub_ps(unsafe { _mm256_loadu_ps(ptr.add(g * 8)) }, mean_v[g]);
                sum_v[g] = _mm256_add_ps(sum_v[g], _mm256_mul_ps(d, d));
            }
            ptr = unsafe { ptr.add(channels) };
        }
        let count_v = _mm256_set1_ps(pixels as f32);
        for (g, &sum) in sum_v.iter().enumerate() {
            let std = _mm256_sqrt_ps(_mm256_div_ps(sum, count_v));
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(g * 8), std) };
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
                let mut got_row = vec![0.0; side * channels];
                for y in 0..side {
                    depthwise_reflect_row(&x, side, y, &w, &b, &mut got_row);
                    let want_row = &want[y * side * channels..(y + 1) * side * channels];
                    for i in 0..want_row.len() {
                        assert_match(
                            got_row[i],
                            want_row[i],
                            &format!("depthwise_row c={channels} side={side} y={y} idx={i}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn max_mean_and_deviation_match_scalar_bit_for_bit() {
        use super::super::backbones::{deviation_scalar, max_mean_scalar};

        let mut rng = Stream(0x5a5a_a5a5_1234_5678);
        macro_rules! check_c {
            ($c:literal) => {{
                for pixels in [1usize, 3, 7, 16, 64] {
                    let data = rng.vec(pixels * $c);
                    let [want_max, want_mean] = max_mean_scalar::<$c>(&data);
                    let mut got_max = [0.0f32; $c];
                    let mut got_mean = [0.0f32; $c];
                    assert!(max_mean(&data, &mut got_max, &mut got_mean));
                    for i in 0..$c {
                        assert_eq!(
                            got_max[i].to_bits(),
                            want_max[i].to_bits(),
                            "max c={} px={pixels} i={i}",
                            $c
                        );
                        assert_eq!(
                            got_mean[i].to_bits(),
                            want_mean[i].to_bits(),
                            "mean c={} px={pixels} i={i}",
                            $c
                        );
                    }
                    let want_dev = deviation_scalar::<$c>(&data, &want_mean);
                    let mut got_dev = [0.0f32; $c];
                    assert!(deviation(&data, &want_mean, &mut got_dev));
                    for i in 0..$c {
                        assert_eq!(
                            got_dev[i].to_bits(),
                            want_dev[i].to_bits(),
                            "dev c={} px={pixels} i={i}",
                            $c
                        );
                    }
                }
            }};
        }
        check_c!(16);
        check_c!(24);
        check_c!(32);
        check_c!(48);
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
            assert_eq!(got.sum_rgb, want.sum_rgb);
            assert_eq!(got.max_d, want.max_d);
            assert_eq!(got.min_d, want.min_d);
            assert_eq!(got.quarter_mid, want.quarter_mid);
            assert_eq!(got.green_range, want.green_range);
            assert_close(got.avx8_max, want.avx8_max, "avx8_max");
            assert_close(got.avx8_mean, want.avx8_mean, "avx8_mean");
            assert_close(got.struct_max, want.struct_max, "struct_max");
        }
    }
}
