//! SIMD kernels for OGSOX v2 convolutions.
//!
//! Every kernel keeps exact ascending reduction order without fused
//! multiply-add by default so outputs match the scalar loops bit for bit;
//! enabling the `fma` feature switches `ogsox_v2` convs to fused multiply-add.

use crate::math::{dense_transposed, relu_in_place};

use super::backbones::{BlockRowMut, Facts, Stem, StemBlock};
use super::gray::{blocks_match_tint_scalar, is_low_chroma_scalar};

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
    mut out: BlockRowMut<'_>,
) {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        // SAFETY: `Page::padded` guarantees each block is in bounds and NEON is
        // part of aarch64.
        unsafe { neon::stem_row(pixels, width, channels, x, y, avx8_stem, struct_stem, out) };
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
    for i in 0..out.len() {
        let block = stem_block_scalar(
            pixels,
            width,
            channels,
            x + i * 4,
            y,
            avx8_stem,
            struct_stem,
        );
        out.set(i, &block);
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
    let mut out = super::backbones::Blocks::default();
    out.resize(1);
    stem_row(
        pixels,
        width,
        channels,
        x,
        y,
        avx8_stem,
        struct_stem,
        out.row_mut(0..1),
    );
    out.block(0)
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
        return StemBlock::solid(avx8_stem, struct_stem, first);
    }

    let mut sums = [0i16; 3];
    let mut green = (u8::MAX, u8::MIN);
    let mut quarters = [[(i16::MIN, i16::MAX); 3]; 4];
    let [mut avx8_max, mut avx8_sum, mut struct_max] = [[0.0f32; 8]; 3];
    let (mut max_d, mut min_d, mut quarter_mid) = ([i16::MIN; 3], [i16::MAX; 3], [0; 3]);
    for (index, &pixel) in block_pixels.iter().enumerate() {
        let quarter = &mut quarters[index / 8 * 2 + index % 4 / 2];
        for ((sum, value), ((max, min), d)) in sums
            .iter_mut()
            .zip(pixel)
            .zip(quarter.iter_mut().zip(differences(pixel)))
        {
            *sum += i16::from(value);
            *max = (*max).max(d);
            *min = (*min).min(d);
        }
        green = (green.0.min(pixel[1]), green.1.max(pixel[1]));
        let avx8 = absolute(avx8_stem, pixel);
        let struct_v2 = absolute(struct_stem, pixel);
        for i in 0..8 {
            avx8_max[i] = avx8_max[i].max(avx8[i]);
            avx8_sum[i] += avx8[i];
            struct_max[i] = struct_max[i].max(struct_v2[i]);
        }
    }
    for quarter in quarters {
        for (i, (max, min)) in quarter.into_iter().enumerate() {
            max_d[i] = max_d[i].max(max);
            min_d[i] = min_d[i].min(min);
            quarter_mid[i] = quarter_mid[i].max((max + min).abs());
        }
    }
    let facts = Facts {
        small: [sums, max_d, min_d, quarter_mid],
        solid: None,
        green_range: green.1 - green.0,
    };
    let avx8_mean = avx8_sum.map(|sum| sum * (1.0 / 16.0));
    StemBlock::new(avx8_stem, avx8_max, avx8_mean, struct_max, facts)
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

/// The columns of a row still to compute, in ascending order.
struct Columns(u64);

impl Columns {
    /// All of `count` columns but those in `repeats`.
    fn new(count: usize, repeats: u64) -> Self {
        assert!((1..=64).contains(&count));
        Self(!repeats & (u64::MAX >> (64 - count)))
    }

    /// The next `N` columns.  The last ones may name a column again, which is
    /// cheaper than a loop for the rest.
    #[inline(always)]
    fn next<const N: usize>(&mut self) -> Option<[usize; N]> {
        if self.0 == 0 {
            return None;
        }
        // Neighbours, the usual case, need no search for each.
        let first = self.0.trailing_zeros() as usize;
        let run = (1 << N) - 1;
        if self.0 >> first & run == run {
            self.0 &= !(run << first);
            return Some(std::array::from_fn(|i| first + i));
        }
        let mut last = first;
        Some(std::array::from_fn(|_| {
            if self.0 != 0 {
                last = self.0.trailing_zeros() as usize;
                self.0 &= self.0 - 1;
            }
            last
        }))
    }
}

/// `out = relu(conv1x1(input, weight, bias))` over a row of at most 64 pixels.
///
/// `weight` is stored transposed as `(inputs, outputs)`.  Columns in `repeats`
/// may be left as they were.
pub(super) fn conv_relu(
    input: &[f32],
    weight: &[f32],
    outputs: usize,
    inputs: usize,
    bias: &[f32],
    repeats: u64,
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
                        [&[]; 2],
                        repeats,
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
                        [&[]; 2],
                        repeats,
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
                        [&[]; 2],
                        repeats,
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
                        [&[]; 2],
                        repeats,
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
                            [&[]; 2],
                            repeats,
                            out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<2, 4, false>(
                        input,
                        weight,
                        inputs,
                        bias,
                        [&[]; 2],
                        repeats,
                        out,
                    );
                    return;
                }
                24 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<3, 3, false>(
                            input,
                            weight,
                            inputs,
                            bias,
                            [&[]; 2],
                            repeats,
                            out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<3, 3, false>(
                        input,
                        weight,
                        inputs,
                        bias,
                        [&[]; 2],
                        repeats,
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
                            [&[]; 2],
                            repeats,
                            out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<4, 2, false>(
                        input,
                        weight,
                        inputs,
                        bias,
                        [&[]; 2],
                        repeats,
                        out,
                    );
                    return;
                }
                48 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<6, 1, false>(
                            input,
                            weight,
                            inputs,
                            bias,
                            [&[]; 2],
                            repeats,
                            out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<6, 1, false>(
                        input,
                        weight,
                        inputs,
                        bias,
                        [&[]; 2],
                        repeats,
                        out,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    conv_relu_scalar(input, weight, outputs, inputs, bias, repeats, out);
}

/// `out = skip + scale * relu(conv1x1(input, weight, bias))` over a row, as
/// [`conv_relu`].
///
/// Fuses the residual add/scale so the tensor is written once instead of
/// making a second pass over `input` and `out`.
pub(super) fn conv_relu_residual(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    skip: &[f32],
    scale: &[f32],
    repeats: u64,
    out: &mut [f32],
) {
    let channels = scale.len();
    assert_eq!(weight.len(), channels * channels);
    assert_eq!(bias.len(), channels);
    assert_eq!(skip.len(), out.len());
    let count = input.len() / channels;
    assert_eq!(input.len(), count * channels);
    assert_eq!(out.len(), count * channels);

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice lengths were checked above and NEON is part of the
        // aarch64 baseline.
        unsafe {
            match channels {
                16 => {
                    neon::conv_relu_batched::<4, 4, true>(
                        input,
                        weight,
                        channels,
                        bias,
                        [skip, scale],
                        repeats,
                        out,
                    );
                    return;
                }
                24 => {
                    neon::conv_relu_batched::<6, 4, true>(
                        input,
                        weight,
                        channels,
                        bias,
                        [skip, scale],
                        repeats,
                        out,
                    );
                    return;
                }
                32 => {
                    neon::conv_relu_batched::<8, 2, true>(
                        input,
                        weight,
                        channels,
                        bias,
                        [skip, scale],
                        repeats,
                        out,
                    );
                    return;
                }
                48 => {
                    neon::conv_relu_batched::<12, 2, true>(
                        input,
                        weight,
                        channels,
                        bias,
                        [skip, scale],
                        repeats,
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
            match channels {
                16 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<2, 4, true>(
                            input,
                            weight,
                            channels,
                            bias,
                            [skip, scale],
                            repeats,
                            out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<2, 4, true>(
                        input,
                        weight,
                        channels,
                        bias,
                        [skip, scale],
                        repeats,
                        out,
                    );
                    return;
                }
                24 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<3, 3, true>(
                            input,
                            weight,
                            channels,
                            bias,
                            [skip, scale],
                            repeats,
                            out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<3, 3, true>(
                        input,
                        weight,
                        channels,
                        bias,
                        [skip, scale],
                        repeats,
                        out,
                    );
                    return;
                }
                32 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<4, 2, true>(
                            input,
                            weight,
                            channels,
                            bias,
                            [skip, scale],
                            repeats,
                            out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<4, 2, true>(
                        input,
                        weight,
                        channels,
                        bias,
                        [skip, scale],
                        repeats,
                        out,
                    );
                    return;
                }
                48 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::conv_relu_batched_fma::<6, 1, true>(
                            input,
                            weight,
                            channels,
                            bias,
                            [skip, scale],
                            repeats,
                            out,
                        );
                        return;
                    }
                    avx2::conv_relu_batched::<6, 1, true>(
                        input,
                        weight,
                        channels,
                        bias,
                        [skip, scale],
                        repeats,
                        out,
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    conv_relu_residual_scalar(input, weight, bias, skip, scale, repeats, out);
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

/// One row of a 3x3 depthwise convolution from three caller-supplied rows
/// `(top, mid, bot)` with horizontally reflected edges, for `side >= 2`.
///
/// Taking three independent row slices lets both single-row `ResBlock` and
/// multi-block streaming pipelines (3-row L1d/L2 rings) share one kernel with
/// zero full-tile intermediates.
///
/// `weight` is stored as `(9, channels)`.  Columns in `repeats` may be left as
/// they were.
pub(super) fn depthwise_reflect_3rows(
    rows: [&[f32]; 3],
    side: usize,
    weight: &[f32],
    bias: &[f32],
    repeats: u64,
    out: &mut [f32],
) {
    let channels = bias.len();
    let row_len = side * channels;
    assert!(side >= 2);
    assert_eq!(weight.len(), 9 * channels);
    assert!(rows.iter().all(|row| row.len() == row_len));
    assert_eq!(out.len(), row_len);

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
                        avx2::depthwise_reflect_3rows_fma::<2>(
                            rows, side, weight, bias, repeats, out,
                        );
                        return;
                    }
                    avx2::depthwise_reflect_3rows::<2>(rows, side, weight, bias, repeats, out);
                    return;
                }
                24 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_3rows_fma::<3>(
                            rows, side, weight, bias, repeats, out,
                        );
                        return;
                    }
                    avx2::depthwise_reflect_3rows::<3>(rows, side, weight, bias, repeats, out);
                    return;
                }
                32 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_3rows_fma::<4>(
                            rows, side, weight, bias, repeats, out,
                        );
                        return;
                    }
                    avx2::depthwise_reflect_3rows::<4>(rows, side, weight, bias, repeats, out);
                    return;
                }
                48 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_3rows_fma::<6>(
                            rows, side, weight, bias, repeats, out,
                        );
                        return;
                    }
                    avx2::depthwise_reflect_3rows::<6>(rows, side, weight, bias, repeats, out);
                    return;
                }
                _ => {}
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice lengths and `side >= 2` were checked above, and NEON
        // is part of the aarch64 baseline.
        unsafe {
            match channels {
                16 => {
                    neon::depthwise_reflect_3rows::<4>(rows, side, weight, bias, repeats, out);
                    return;
                }
                24 => {
                    neon::depthwise_reflect_3rows::<6>(rows, side, weight, bias, repeats, out);
                    return;
                }
                32 => {
                    neon::depthwise_reflect_3rows::<8>(rows, side, weight, bias, repeats, out);
                    return;
                }
                48 => {
                    neon::depthwise_reflect_3rows::<12>(rows, side, weight, bias, repeats, out);
                    return;
                }
                _ => {}
            }
        }
    }

    depthwise_reflect_3rows_scalar(rows, side, weight, bias, repeats, out);
}

/// Update per-channel `max` and running `sum` over one row in ascending order.
pub(super) fn max_sum_row(row: &[f32], max: &mut [f32], sum: &mut [f32]) {
    let channels = max.len();
    assert_eq!(sum.len(), channels);
    assert!(row.len().is_multiple_of(channels));
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: slice lengths were checked above and AVX2 was detected.
        unsafe {
            match channels {
                16 => {
                    avx2::max_sum_row::<2>(row, max, sum);
                    return;
                }
                24 => {
                    avx2::max_sum_row::<3>(row, max, sum);
                    return;
                }
                32 => {
                    avx2::max_sum_row::<4>(row, max, sum);
                    return;
                }
                48 => {
                    avx2::max_sum_row::<6>(row, max, sum);
                    return;
                }
                _ => {}
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice lengths were checked above and NEON is part of the
        // aarch64 baseline.
        unsafe {
            match channels {
                16 => return neon::max_sum_row::<4>(row, max, sum),
                24 => return neon::max_sum_row::<6>(row, max, sum),
                32 => return neon::max_sum_row::<8>(row, max, sum),
                48 => return neon::max_sum_row::<12>(row, max, sum),
                _ => {}
            }
        }
    }
    for pixel in row.chunks_exact(channels) {
        for c in 0..channels {
            max[c] = max[c].max(pixel[c]);
            sum[c] += pixel[c];
        }
    }
}

/// Compute `limit * (d * inv_mhp) / (|d * inv_mhp| + limit)` for a row of
/// 3-channel differences.
pub(super) fn soft_clamp_row(d: &[[f32; 3]], inv_mhp: [f32; 3], limit: f32, out: &mut [[f32; 3]]) {
    assert_eq!(d.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: slice lengths were checked above and AVX2 was detected.
        unsafe { avx2::soft_clamp_row(d, inv_mhp, limit, out) };
        return;
    }
    for (src, dst) in d.iter().zip(out.iter_mut()) {
        for i in 0..3 {
            let v = src[i] * inv_mhp[i];
            dst[i] = limit * v / (v.abs() + limit);
        }
    }
}

/// Whether every pixel and every whole 16x16 block stays close to `tint`, the
/// expected cast per luma bin.
pub(super) fn blocks_match_tint(
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    tint: &[[i32; 16]; 2],
) -> bool {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        // Bins too rare to be limited by `TINT_MAX` can hold any cast.
        let narrow = tint.map(|side| side.map(|cast| i8::try_from(cast).ok()));
        if narrow.iter().flatten().all(Option::is_some) {
            let narrow = narrow.map(|side| side.map(Option::unwrap_or_default));
            let pixels = &pixels[..width * height * channels];
            // SAFETY: the slice covers the frame and NEON is part of aarch64.
            return unsafe { neon::blocks_match_tint(pixels, width, channels, &narrow) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if (channels == 3 || channels == 4) && is_x86_feature_detected!("avx2") {
        // Bins too rare to be limited by `TINT_MAX` can hold any cast.
        let narrow = tint.map(|side| side.map(|cast| i8::try_from(cast).ok()));
        if narrow.iter().flatten().all(Option::is_some) {
            let narrow = narrow.map(|side| side.map(Option::unwrap_or_default));
            // SAFETY: AVX2 was detected, and every chunk is sixteen whole rows.
            return pixels[..width * height * channels]
                .chunks_exact(width * channels * 16)
                .all(|rows| unsafe {
                    avx2::rows_surely_match_tint(rows, width, channels, &narrow)
                        || avx2::blocks_match_tint(rows, width, 16, channels, &narrow)
                });
        }
    }
    blocks_match_tint_scalar(pixels, width, height, channels, tint)
}

fn conv_relu_scalar(
    input: &[f32],
    weight: &[f32],
    outputs: usize,
    inputs: usize,
    bias: &[f32],
    repeats: u64,
    out: &mut [f32],
) {
    let mut columns = Columns::new(out.len() / outputs, repeats);
    while let Some([x]) = columns.next() {
        let out = &mut out[x * outputs..][..outputs];
        let input = &input[x * inputs..][..inputs];
        dense_transposed(input, weight, outputs, inputs, bias, out);
        relu_in_place(out);
    }
}

fn conv_relu_residual_scalar(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    skip: &[f32],
    scale: &[f32],
    repeats: u64,
    out: &mut [f32],
) {
    let channels = scale.len();
    conv_relu_scalar(input, weight, channels, channels, bias, repeats, out);
    let mut columns = Columns::new(out.len() / channels, repeats);
    while let Some([x]) = columns.next() {
        let out = &mut out[x * channels..][..channels];
        for ((value, skip), scale) in out.iter_mut().zip(&skip[x * channels..]).zip(scale) {
            *value = skip + scale * *value;
        }
    }
}

fn depthwise_reflect_3rows_scalar(
    rows: [&[f32]; 3],
    side: usize,
    weight: &[f32],
    bias: &[f32],
    repeats: u64,
    out: &mut [f32],
) {
    let channels = bias.len();
    let around = |at: usize| {
        let before = if at == 0 { 1 } else { at - 1 };
        let after = if at + 1 == side { side - 2 } else { at + 1 };
        [before, at, after]
    };
    for (x, out) in out.chunks_exact_mut(channels).enumerate() {
        if repeats >> x & 1 == 1 {
            continue;
        }
        out.copy_from_slice(bias);
        let mut kernel = weight.chunks_exact(channels);
        for row in rows {
            for (nx, weights) in around(x).into_iter().zip(&mut kernel) {
                let pixel = &row[nx * channels..][..channels];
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

    use super::super::backbones::{BlockRowMut, Facts, INV_255, INV_4080, Stem, StemBlock};
    use super::super::gray::{TINT_BLOCK_LIMIT, TINT_PIXEL_MAX};
    use super::{Columns, is_low_chroma_scalar};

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

    /// The largest, the smallest and the largest `|max + min|` of a 2x2 quarter
    /// for three differences of sixteen pixels, grouped by quarter.  Each comes
    /// in the low three lanes, and the fourth repeats the third.
    #[inline(always)]
    unsafe fn diff_stats([a, b, c]: [[int16x8_t; 2]; 3]) -> [int16x4_t; 3] {
        unsafe {
            // Pairs of pixels, then quarters: four of `a` and four of `b` in one
            // vector, four of `c` twice in the other.
            let c_most = vpmaxq_s16(c[0], c[1]);
            let c_least = vpminq_s16(c[0], c[1]);
            let most = [
                vpmaxq_s16(vpmaxq_s16(a[0], a[1]), vpmaxq_s16(b[0], b[1])),
                vpmaxq_s16(c_most, c_most),
            ];
            let least = [
                vpminq_s16(vpminq_s16(a[0], a[1]), vpminq_s16(b[0], b[1])),
                vpminq_s16(c_least, c_least),
            ];
            let middle = [0, 1].map(|i| vabsq_s16(vaddq_s16(most[i], least[i])));
            let largest = |v: [int16x8_t; 2]| {
                let v = vpmaxq_s16(v[0], v[1]);
                vget_low_s16(vpmaxq_s16(v, v))
            };
            let smallest = vpminq_s16(least[0], least[1]);
            [
                largest(most),
                vget_low_s16(vpminq_s16(smallest, smallest)),
                largest(middle),
            ]
        }
    }

    #[inline(always)]
    unsafe fn first_three(v: int16x4_t) -> [i16; 3] {
        let v = unsafe { vget_lane_u64::<0>(vreinterpret_u64_s16(v)) };
        [v as i16, (v >> 16) as i16, (v >> 32) as i16]
    }

    /// The weights of a [`Stem`] per input channel, then its bias.
    struct StemVectors([[float32x4_t; 2]; 4]);

    impl StemVectors {
        #[inline(always)]
        unsafe fn load(stem: &Stem) -> Self {
            let ([r, g, b], bias) = stem.weights();
            // SAFETY: each array holds eight values.
            Self(
                [r, g, b, bias]
                    .map(|v| unsafe { [vld1q_f32(v.as_ptr()), vld1q_f32(v.as_ptr().add(4))] }),
            )
        }

        /// The outputs for the colour in `LANE` of the three channels.
        #[inline(always)]
        unsafe fn eval<const LANE: i32>(&self, [r, g, b]: [float32x4_t; 3]) -> [float32x4_t; 2] {
            let [wr, wg, wb, bias] = &self.0;
            [0, 1].map(|i| unsafe {
                let sum = mla_laneq::<LANE>(bias[i], wr[i], r);
                mla_laneq::<LANE>(mla_laneq::<LANE>(sum, wg[i], g), wb[i], b)
            })
        }
    }

    /// Reduce a row of 4x4 blocks of interleaved RGB or RGBA pixels, taking the
    /// same shortcuts as the AVX2 kernel and repeating any block, not only a
    /// solid one, that equals the one before it.
    ///
    /// # Safety
    ///
    /// Caller guarantees each block in `out` is inside `pixels` with row width
    /// `width`, and `channels` is 3 or 4.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn stem_row(
        pixels: &[u8],
        width: usize,
        channels: usize,
        x: usize,
        y: usize,
        avx8_stem: &Stem,
        struct_stem: &Stem,
        mut out: BlockRowMut<'_>,
    ) {
        const X: u8 = 0xff;
        // Four pixels to `rrrr gggg bbbb` and zeros.
        const BY_CHANNEL: [[u8; 16]; 2] = [
            [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, X, X, X, X],
            [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, X, X, X, X],
        ];
        // The first pixel of such a row, four times.
        const FIRST: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, X, X, X, X];
        // Row-major pixels to the 2x2 quarters `diff_stats` reads.
        const BY_QUARTER: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

        let row_bytes = width * channels;
        // SAFETY: the caller guarantees every block read is inside `pixels`.
        unsafe {
            let row_base = pixels.as_ptr().add(y * row_bytes + x * channels);
            let by_channel = vld1q_u8(BY_CHANNEL[channels - 3].as_ptr());
            let first = vld1q_u8(FIRST.as_ptr());
            let by_quarter = vld1q_u8(BY_QUARTER.as_ptr());
            let avx8 = StemVectors::load(avx8_stem);
            let struct_v2 = StemVectors::load(struct_stem);
            let zero = vdupq_n_f32(0.0);
            // The last block and its rows, which no pixels equal at first.
            let mut block = StemBlock::default();
            let mut before = [vdupq_n_u8(X); 4];

            for col in 0..out.len() {
                // Four rows of `rrrr gggg bbbb`, transposed into one vector per
                // channel.
                let base = row_base.add(col * 4 * channels);
                let rows: [uint8x16_t; 4] = std::array::from_fn(|dy| {
                    let row = base.add(dy * row_bytes);
                    // Four RGB pixels are 12 bytes, and the last ones of the
                    // page have nothing readable after them.
                    let pixels = if channels == 3 {
                        let low = vcombine_u8(vld1_u8(row), vdup_n_u8(0));
                        let high = row.add(8).cast::<u32>().read_unaligned();
                        vreinterpretq_u8_u32(vsetq_lane_u32::<2>(high, vreinterpretq_u32_u8(low)))
                    } else {
                        vld1q_u8(row)
                    };
                    vqtbl1q_u8(pixels, by_channel)
                });
                let differ = |others: [uint8x16_t; 4]| {
                    let [a, b, c, d]: [uint8x16_t; 4] =
                        std::array::from_fn(|i| veorq_u8(rows[i], others[i]));
                    let any = vorrq_u8(vorrq_u8(a, b), vorrq_u8(c, d));
                    vmaxvq_u32(vreinterpretq_u32_u8(any)) != 0
                };
                // Margins, flat fills and smooth paper run on.
                if !differ(before) {
                    out.set(col, &block);
                    continue;
                }
                before = rows;
                let flat = vqtbl1q_u8(rows[0], first);
                if !differ([flat; 4]) {
                    let color = [
                        vgetq_lane_u8::<0>(flat),
                        vgetq_lane_u8::<4>(flat),
                        vgetq_lane_u8::<8>(flat),
                    ];
                    block = StemBlock::solid(avx8_stem, struct_stem, color);
                    out.set(col, &block);
                    continue;
                }
                let [p0, p1, p2, p3] = rows.map(|row| vreinterpretq_u32_u8(row));
                let join = |a, b| (vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b));
                let (rg0, rg1) = join(vzip1q_u32(p0, p1), vzip1q_u32(p2, p3));
                let (b0, b1) = join(vzip2q_u32(p0, p1), vzip2q_u32(p2, p3));
                let planes = [
                    vzip1q_u64(rg0, rg1),
                    vzip2q_u64(rg0, rg1),
                    vzip1q_u64(b0, b1),
                ]
                .map(|v| vreinterpretq_u8_u64(v));

                let sums = planes.map(|v| vaddlvq_u8(v) as i16);
                let (darkest, brightest) = (vminvq_u8(planes[1]), vmaxvq_u8(planes[1]));
                let [r, g, b] = planes.map(|v| vqtbl1q_u8(v, by_quarter));
                let difference = |a, b| {
                    [
                        vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(a), vget_low_u8(b))),
                        vreinterpretq_s16_u16(vsubl_high_u8(a, b)),
                    ]
                };
                let stats = diff_stats([difference(r, g), difference(g, b), difference(r, b)]);
                let [max_d, min_d, quarter_mid] = stats.map(|v| first_three(v));

                let finish = |a_max: [float32x4_t; 2],
                              a_abs_mean: [float32x4_t; 2],
                              a_mean: [float32x4_t; 2],
                              s_max: [float32x4_t; 2]| {
                    let mut block = StemBlock {
                        facts: Facts {
                            small: [sums, max_d, min_d, quarter_mid],
                            solid: None,
                            green_range: brightest - darkest,
                        },
                        ..StemBlock::default()
                    };
                    for i in 0..2 {
                        vst1q_f32(block.avx8.as_mut_ptr().add(i * 4), a_max[i]);
                        vst1q_f32(block.avx8.as_mut_ptr().add(8 + i * 4), a_mean[i]);
                        vst1q_f32(block.avx8_mean.as_mut_ptr().add(i * 4), a_abs_mean[i]);
                        vst1q_f32(block.struct_max.as_mut_ptr().add(i * 4), s_max[i]);
                    }
                    block
                };

                // Gray pixels, plain or under one tint, lie on a line through
                // colour space.  A stem is linear, so its largest absolute
                // outputs are at the line's ends, and where no output changes
                // sign in between, the mean of the absolute outputs is that of
                // the mean colour.
                let mean = sums.map(|sum| f32::from(sum) * INV_4080);
                if max_d == min_d {
                    let ends = [darkest, brightest].map(|green| {
                        let green = i16::from(green);
                        [green + max_d[0], green, green - max_d[1]]
                            .map(|value| f32::from(value) * INV_255)
                    });
                    let colors: [float32x4_t; 3] = std::array::from_fn(|i| {
                        vld1q_f32([ends[0][i], ends[1][i], mean[i], 0.0].as_ptr())
                    });
                    let (a0, a1) = (avx8.eval::<0>(colors), avx8.eval::<1>(colors));
                    let [f0, f1] = [0, 1].map(|i| {
                        veorq_s32(vreinterpretq_s32_f32(a0[i]), vreinterpretq_s32_f32(a1[i]))
                    });
                    if vminvq_s32(vorrq_s32(f0, f1)) >= 0 {
                        let larger = |a: [float32x4_t; 2], b: [float32x4_t; 2]| {
                            [0, 1].map(|i| vmaxq_f32(vabsq_f32(a[i]), vabsq_f32(b[i])))
                        };
                        let a_mean = avx8.eval::<2>(colors);
                        let (s0, s1) = (struct_v2.eval::<0>(colors), struct_v2.eval::<1>(colors));
                        let a_abs_mean = a_mean.map(|v| vabsq_f32(v));
                        block = finish(larger(a0, a1), a_abs_mean, a_mean, larger(s0, s1));
                        out.set(col, &block);
                        continue;
                    }
                }

                let units = planes.map(|v| {
                    let (low, high) = (vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v));
                    [
                        vmovl_u16(vget_low_u16(low)),
                        vmovl_high_u16(low),
                        vmovl_u16(vget_low_u16(high)),
                        vmovl_high_u16(high),
                    ]
                    .map(|v| vmulq_n_f32(vcvtq_f32_u32(v), INV_255))
                });
                let (mut a_max, mut a_sum, mut s_max) = ([zero; 2], [zero; 2], [zero; 2]);
                for row in 0..4 {
                    let colors = units.map(|unit| unit[row]);
                    let mut add = |a: [float32x4_t; 2], s: [float32x4_t; 2]| {
                        for i in 0..2 {
                            let a = vabsq_f32(a[i]);
                            a_max[i] = vmaxq_f32(a_max[i], a);
                            a_sum[i] = vaddq_f32(a_sum[i], a);
                            s_max[i] = vmaxq_f32(s_max[i], vabsq_f32(s[i]));
                        }
                    };
                    add(avx8.eval::<0>(colors), struct_v2.eval::<0>(colors));
                    add(avx8.eval::<1>(colors), struct_v2.eval::<1>(colors));
                    add(avx8.eval::<2>(colors), struct_v2.eval::<2>(colors));
                    add(avx8.eval::<3>(colors), struct_v2.eval::<3>(colors));
                }
                let a_mean = avx8.eval::<0>(mean.map(|value| vdupq_n_f32(value)));
                let a_abs_mean = a_sum.map(|sum| vmulq_n_f32(sum, 1.0 / 16.0));
                block = finish(a_max, a_abs_mean, a_mean, s_max);
                out.set(col, &block);
            }
        }
    }

    /// Whether every pixel and every whole 16x16 block of a frame of whole rows
    /// stays close to `tint`.
    ///
    /// # Safety
    ///
    /// Caller guarantees `channels` is 3 or 4.
    pub(super) unsafe fn blocks_match_tint(
        pixels: &[u8],
        width: usize,
        channels: usize,
        tint: &[[i8; 16]; 2],
    ) -> bool {
        // SAFETY: every load is of sixteen pixels of a chunk that long.
        unsafe {
            let tint = tint.each_ref().map(|tint| vld1q_s8(tint.as_ptr()));
            // `mangafilters::luma`, shifted down to its bin.
            let bin = |r: uint16x8_t, g: uint16x8_t, b: uint16x8_t| {
                let low = vmull_n_u16(vget_low_u16(g), 46_871);
                let low = vmlal_n_u16(low, vget_low_u16(r), 13_933);
                let low = vmlal_n_u16(low, vget_low_u16(b), 4_732);
                let high = vmull_high_n_u16(g, 46_871);
                let high = vmlal_high_n_u16(high, r, 13_933);
                let high = vmlal_high_n_u16(high, b, 4_732);
                let luma = vrshrn_high_n_u32::<16>(vrshrn_n_u32::<16>(low), high);
                vshrn_n_u16::<4>(luma)
            };
            let mut sums = vec![[vdupq_n_s32(0); 2]; width / 16];
            for rows in pixels.chunks_exact(width * channels * 16) {
                sums.fill([vdupq_n_s32(0); 2]);
                let mut furthest = vdupq_n_s16(0);
                for row in rows.chunks_exact(width * channels) {
                    for (sums, block) in sums.iter_mut().zip(row.chunks_exact(16 * channels)) {
                        let [r, g, b] = if channels == 3 {
                            let uint8x16x3_t(r, g, b) = vld3q_u8(block.as_ptr());
                            [r, g, b]
                        } else {
                            let uint8x16x4_t(r, g, b, _) = vld4q_u8(block.as_ptr());
                            [r, g, b]
                        };
                        let low = [r, g, b].map(|v| vmovl_u8(vget_low_u8(v)));
                        let high = [r, g, b].map(|v| vmovl_high_u8(v));
                        let bins = vcombine_u8(
                            bin(low[0], low[1], low[2]),
                            bin(high[0], high[1], high[2]),
                        );
                        for ((sum, tint), side) in sums.iter_mut().zip(tint).zip([0, 2]) {
                            let expected = vqtbl1q_s8(tint, bins);
                            let cast = |v: [uint16x8_t; 3]| {
                                vreinterpretq_s16_u16(vsubq_u16(v[side], v[1]))
                            };
                            let offsets = [
                                vsubw_s8(cast(low), vget_low_s8(expected)),
                                vsubw_high_s8(cast(high), expected),
                            ];
                            for offset in offsets {
                                furthest = vmaxq_s16(furthest, vabsq_s16(offset));
                                *sum = vpadalq_s16(*sum, offset);
                            }
                        }
                    }
                }
                let far = |sum: &int32x4_t| vaddvq_s32(*sum).abs() > TINT_BLOCK_LIMIT;
                if i32::from(vmaxvq_s16(furthest)) > TINT_PIXEL_MAX
                    || sums.as_flattened().iter().any(far)
                {
                    return false;
                }
            }
            true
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
        [skip, scale]: [&[f32]; 2],
        repeats: u64,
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

        let mut columns = Columns::new(count, repeats);
        let w_base = weight.as_ptr();
        let in_base = input.as_ptr();
        let out_base = out.as_mut_ptr();
        let skip_base = skip.as_ptr();

        while let Some(at) = columns.next::<PIXELS>() {
            let mut acc = [[zero; OUT_VECS]; PIXELS];
            let mut c = 0usize;
            while c + 4 <= inputs {
                unsafe {
                    // Load four input columns per pixel so `fmul` can index
                    // lanes directly without scalar broadcasts.
                    let mut xv = [zero; PIXELS];
                    for (px, slot) in xv.iter_mut().enumerate() {
                        *slot = vld1q_f32(in_base.add(at[px] * inputs + c));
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
                        *slot = vld1q_dup_f32(in_base.add(at[px] * inputs + c));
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
            // Indexed, because loops over `acc`'s iterators are not unrolled and
            // cost about as much as the sums of a narrow layer.
            for px in 0..PIXELS {
                unsafe {
                    let op = out_base.add(at[px] * outputs);
                    // Dangling unless `RESIDUAL`.
                    let sp = skip_base.wrapping_add(at[px] * outputs);
                    for g in 0..OUT_VECS {
                        let sum = vaddq_f32(acc[px][g], bias_v[g]);
                        // Matches scalar `if value < 0.0 { 0.0 } else { value }`
                        // bit for bit, including -0.0 and NaN.
                        let relu = vbslq_f32(vcltq_f32(sum, zero), zero, sum);
                        let result = if RESIDUAL {
                            mla(vld1q_f32(sp.add(g * 4)), scale_v[g], relu)
                        } else {
                            relu
                        };
                        vst1q_f32(op.add(g * 4), result);
                    }
                }
            }
        }
    }

    /// Update per-channel `max` and running `sum` over a row in ascending order.
    ///
    /// # Safety
    ///
    /// Caller guarantees `max.len() == sum.len() == VECS * 4`, and `row.len()`
    /// is a multiple of `VECS * 4`.
    pub(super) unsafe fn max_sum_row<const VECS: usize>(
        row: &[f32],
        max: &mut [f32],
        sum: &mut [f32],
    ) {
        // SAFETY: the caller guarantees the lengths.
        unsafe {
            let load = |from: *const f32| -> [float32x4_t; VECS] {
                std::array::from_fn(|g| vld1q_f32(from.add(g * 4)))
            };
            let (mut max_v, mut sum_v) = (load(max.as_ptr()), load(sum.as_ptr()));
            for pixel in row.chunks_exact(VECS * 4) {
                let values = load(pixel.as_ptr());
                for g in 0..VECS {
                    // Ignores NaN, like `f32::max`.
                    max_v[g] = vmaxnmq_f32(max_v[g], values[g]);
                    sum_v[g] = vaddq_f32(sum_v[g], values[g]);
                }
            }
            for g in 0..VECS {
                vst1q_f32(max.as_mut_ptr().add(g * 4), max_v[g]);
                vst1q_f32(sum.as_mut_ptr().add(g * 4), sum_v[g]);
            }
        }
    }

    /// One vector of channels for the `N` columns after the one at `rows`.
    ///
    /// Each input is loaded once for the three columns it reaches, which are
    /// otherwise what bounds the loop.  Every sum still ascends through the
    /// kernel.
    ///
    /// # Safety
    ///
    /// Caller guarantees `N + 2` readable columns, `channels` apart, in every row
    /// and `N` writable ones at `out`.
    #[inline(always)]
    unsafe fn depthwise_span<const N: usize>(
        rows: [*const f32; 3],
        channels: usize,
        weight: &[float32x4_t; 9],
        bias: float32x4_t,
        out: *mut f32,
    ) {
        unsafe {
            let mut acc = [bias; N];
            for (row, weight) in rows.into_iter().zip(weight.as_chunks::<3>().0) {
                for i in 0..N + 2 {
                    let value = vld1q_f32(row.add(i * channels));
                    for (k, &weight) in weight.iter().enumerate() {
                        if i >= k && i - k < N {
                            acc[i - k] = mla(acc[i - k], value, weight);
                        }
                    }
                }
            }
            for (i, sum) in acc.into_iter().enumerate() {
                vst1q_f32(out.add(i * channels), sum);
            }
        }
    }

    /// # Safety
    ///
    /// Caller guarantees `side >= 2`, `weight.len() == 9 * VECS * 4`,
    /// `bias.len() == VECS * 4`, and `top`, `mid`, `bot`, `out` all have
    /// length `side * VECS * 4`.
    pub(super) unsafe fn depthwise_reflect_3rows<const VECS: usize>(
        rows: [&[f32]; 3],
        side: usize,
        weight: &[f32],
        bias: &[f32],
        repeats: u64,
        out: &mut [f32],
    ) {
        let channels = VECS * 4;
        let right = side - 1;
        for at in (0..channels).step_by(4) {
            // SAFETY: the caller guarantees the lengths, and every column read
            // or written below is less than `side`.
            unsafe {
                let weight: [float32x4_t; 9] =
                    std::array::from_fn(|k| vld1q_f32(weight.as_ptr().add(k * channels + at)));
                let bias = vld1q_f32(bias.as_ptr().add(at));
                let out = out.as_mut_ptr().add(at);
                let rows = rows.map(|row| row.as_ptr().add(at));

                // The edges reflect, so both their neighbours are the same one.
                for (x, near) in [(0, 1), (right, right - 1)] {
                    let mut sum = bias;
                    for (row, weight) in rows.into_iter().zip(weight.as_chunks::<3>().0) {
                        let near = vld1q_f32(row.add(near * channels));
                        sum = mla(sum, near, weight[0]);
                        sum = mla(sum, vld1q_f32(row.add(x * channels)), weight[1]);
                        sum = mla(sum, near, weight[2]);
                    }
                    vst1q_f32(out.add(x * channels), sum);
                }

                let mut x = 1;
                loop {
                    // The next column to compute, or the end.
                    x += (!repeats)
                        .checked_shr(x as u32)
                        .unwrap_or(0)
                        .trailing_zeros() as usize;
                    if x >= right {
                        break;
                    }
                    // The last columns of a row are cheaper to compute again
                    // than one by one.
                    let (from, count) = match right - x {
                        8.. => (x, 8),
                        _ if right > 8 => (right - 8, 8),
                        4.. => (x, 4),
                        _ if right > 4 => (right - 4, 4),
                        _ => (x, 1),
                    };
                    let rows = rows.map(|row| row.add((from - 1) * channels));
                    let out = out.add(from * channels);
                    match count {
                        8 => depthwise_span::<8>(rows, channels, &weight, bias, out),
                        4 => depthwise_span::<4>(rows, channels, &weight, bias, out),
                        _ => depthwise_span::<1>(rows, channels, &weight, bias, out),
                    }
                    x = from + count;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::super::backbones::{BlockRowMut, Facts, INV_255, INV_4080, Stem, StemBlock};
    use super::super::gray::{TINT_BLOCK_LIMIT, TINT_PIXEL_MAX};
    use super::{Columns, is_low_chroma_scalar};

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

    /// The largest, the smallest and the largest `|max + min|` of a 2x2 quarter
    /// for three differences of sixteen pixels, grouped by quarter.  Each comes
    /// in the low three lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn diff_stats([a, b, c]: [__m256i; 3]) -> [__m128i; 3] {
        // Interleave to one `a b c c` per pixel, so all three reduce at once:
        // pixels 0-3 and 8-11 in `low`, the others in `high`.
        let (ab, cc) = (_mm256_unpacklo_epi16(a, b), _mm256_unpacklo_epi16(c, c));
        let low = [_mm256_unpacklo_epi32(ab, cc), _mm256_unpackhi_epi32(ab, cc)];
        let (ab, cc) = (_mm256_unpackhi_epi16(a, b), _mm256_unpackhi_epi16(c, c));
        let high = [_mm256_unpacklo_epi32(ab, cc), _mm256_unpackhi_epi32(ab, cc)];

        let quarters = |pick: fn(__m256i, __m256i) -> __m256i| {
            let (low, high) = (pick(low[0], low[1]), pick(high[0], high[1]));
            pick(
                _mm256_unpacklo_epi64(low, high),
                _mm256_unpackhi_epi64(low, high),
            )
        };
        let most = quarters(|a, b| _mm256_max_epi16(a, b));
        let least = quarters(|a, b| _mm256_min_epi16(a, b));
        let middle = _mm256_abs_epi16(_mm256_add_epi16(most, least));

        let reduce = |v: __m256i, pick: fn(__m128i, __m128i) -> __m128i| {
            let v = pick(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            pick(v, _mm_unpackhi_epi64(v, v))
        };
        [
            reduce(most, |a, b| _mm_max_epi16(a, b)),
            reduce(least, |a, b| _mm_min_epi16(a, b)),
            reduce(middle, |a, b| _mm_max_epi16(a, b)),
        ]
    }

    /// The smallest of sixteen bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn hmin_epu8(v: __m128i) -> u8 {
        let pairs = _mm_min_epu8(v, _mm_srli_epi16::<8>(v));
        _mm_cvtsi128_si32(_mm_minpos_epu16(pairs)) as u8
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn first_three(v: __m128i) -> [i16; 3] {
        let v = _mm_cvtsi128_si64(v);
        [v as i16, (v >> 16) as i16, (v >> 32) as i16]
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
                mut out: BlockRowMut<'_>,
            ) {
                let row_bytes = width * channels;
                let row_base = unsafe { pixels.as_ptr().add(y * row_bytes + x * channels) };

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
                    let by_channel = if channels == 3 {
                        _mm_setr_epi8(0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, -1, -1, -1, -1)
                    } else {
                        _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, -1, -1, -1, -1)
                    };
                    // Row-major pixels to the 2x2 quarters `diff_stats` reads.
                    let by_quarter =
                        _mm_setr_epi8(0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15);
                    let unit = _mm256_set1_ps(INV_255);
                    // The last solid block, and a row of its pixels as loaded.
                    let mut solid = StemBlock::default();
                    let mut solid_row = zero;

                    for col in 0..out.len() {
                        // Four rows of `rrrr gggg bbbb`, transposed into one
                        // vector per channel.
                        let base = row_base.add(col * 4 * channels);
                        let [p0, p1, p2, p3]: [__m128i; 4] = std::array::from_fn(|dy| {
                            let row = base.add(dy * row_bytes);
                            // Four RGB pixels are 12 bytes, and the last ones
                            // of the page have nothing readable after them.
                            let pixels = if channels == 3 {
                                _mm_insert_epi32::<2>(
                                    _mm_loadl_epi64(row.cast()),
                                    row.add(8).cast::<i32>().read_unaligned(),
                                )
                            } else {
                                _mm_loadu_si128(row.cast())
                            };
                            _mm_shuffle_epi8(pixels, by_channel)
                        });
                        // Margins and flat fills run on, so try that first.
                        let changed = [p0, p1, p2, p3]
                            .map(|row| _mm_xor_si128(row, solid_row))
                            .into_iter()
                            .fold(zero, |a, b| _mm_or_si128(a, b));
                        if _mm_testz_si128(changed, changed) == 1 && solid.facts.solid.is_some() {
                            out.set(col, &solid);
                            continue;
                        }
                        let (rg0, rg1) = (_mm_unpacklo_epi32(p0, p1), _mm_unpacklo_epi32(p2, p3));
                        let rv = _mm_unpacklo_epi64(rg0, rg1);
                        let gv = _mm_unpackhi_epi64(rg0, rg1);
                        let bv = _mm_unpacklo_epi64(
                            _mm_unpackhi_epi32(p0, p1),
                            _mm_unpackhi_epi32(p2, p3),
                        );

                        let first = [rv, gv, bv].map(|v| _mm_cvtsi128_si32(v) as u8);
                        let eq = _mm_and_si128(
                            _mm_and_si128(
                                _mm_cmpeq_epi8(rv, _mm_set1_epi8(first[0] as i8)),
                                _mm_cmpeq_epi8(gv, _mm_set1_epi8(first[1] as i8)),
                            ),
                            _mm_cmpeq_epi8(bv, _mm_set1_epi8(first[2] as i8)),
                        );
                        if _mm_movemask_epi8(eq) == 0xffff {
                            solid = StemBlock::solid(avx8_stem, struct_stem, first);
                            solid_row = p0;
                            out.set(col, &solid);
                            continue;
                        }

                        let sums = [rv, gv, bv].map(|v| {
                            let halves = _mm_sad_epu8(v, zero);
                            let sum = _mm_add_epi32(halves, _mm_unpackhi_epi64(halves, halves));
                            _mm_cvtsi128_si32(sum) as i16
                        });
                        let darkest = hmin_epu8(gv);
                        let brightest = !hmin_epu8(_mm_xor_si128(gv, _mm_set1_epi8(-1)));
                        let [r16, g16, b16] = [rv, gv, bv]
                            .map(|v| _mm256_cvtepu8_epi16(_mm_shuffle_epi8(v, by_quarter)));
                        let stats = diff_stats([
                            _mm256_sub_epi16(r16, g16),
                            _mm256_sub_epi16(g16, b16),
                            _mm256_sub_epi16(r16, b16),
                        ]);
                        let [max_d, min_d, quarter_mid] = stats.map(|v| first_three(v));

                        let a_eval =
                            |[r, g, b]: [__m256; 3]| mla(mla(mla(a_bv, r, a_wr), g, a_wg), b, a_wb);
                        let s_eval =
                            |[r, g, b]: [__m256; 3]| mla(mla(mla(s_bv, r, s_wr), g, s_wg), b, s_wb);
                        let a_mean =
                            a_eval(sums.map(|sum| _mm256_set1_ps(f32::from(sum) * INV_4080)));
                        let finish = |a_max, a_abs_mean, s_max| {
                            let mut block = StemBlock {
                                facts: Facts {
                                    small: [sums, max_d, min_d, quarter_mid],
                                    solid: None,
                                    green_range: brightest - darkest,
                                },
                                ..StemBlock::default()
                            };
                            _mm256_storeu_ps(block.avx8.as_mut_ptr(), a_max);
                            _mm256_storeu_ps(block.avx8.as_mut_ptr().add(8), a_mean);
                            _mm256_storeu_ps(block.avx8_mean.as_mut_ptr(), a_abs_mean);
                            _mm256_storeu_ps(block.struct_max.as_mut_ptr(), s_max);
                            block
                        };

                        // Gray pixels, plain or under one tint, lie on a line
                        // through colour space.  A stem is linear, so its
                        // largest absolute outputs are at the line's ends, and
                        // where no output changes sign in between, the mean of
                        // the absolute outputs is that of the mean colour.
                        if max_d == min_d {
                            let ends = [darkest, brightest].map(|green| {
                                let green = i16::from(green);
                                [green + max_d[0], green, green - max_d[1]]
                                    .map(|value| _mm256_set1_ps(f32::from(value) * INV_255))
                            });
                            let [a0, a1] = ends.map(|color| a_eval(color));
                            if _mm256_movemask_ps(_mm256_xor_ps(a0, a1)) == 0 {
                                let [s0, s1] = ends.map(|color| s_eval(color));
                                let abs = |v| _mm256_and_ps(v, abs_mask);
                                out.set(
                                    col,
                                    &finish(
                                        _mm256_max_ps(abs(a0), abs(a1)),
                                        abs(a_mean),
                                        _mm256_max_ps(abs(s0), abs(s1)),
                                    ),
                                );
                                continue;
                            }
                        }

                        let mut a_max = _mm256_setzero_ps();
                        let mut a_sum0 = _mm256_setzero_ps();
                        let mut a_sum1 = _mm256_setzero_ps();
                        let mut s_max = _mm256_setzero_ps();

                        let mut units = [[0.0f32; 16]; 3];
                        for (units, v) in units.iter_mut().zip([rv, gv, bv]) {
                            for (half, v) in [v, _mm_srli_si128::<8>(v)].into_iter().enumerate() {
                                let wide = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
                                _mm256_storeu_ps(
                                    units.as_mut_ptr().add(half * 8),
                                    _mm256_mul_ps(wide, unit),
                                );
                            }
                        }

                        // Row-major order matches `stem_block_scalar` bit for
                        // bit when `fma` is disabled. With `fma` enabled, two
                        // independent sum chains hide the add latency.
                        let [red, green, blue] = &units;
                        for step in 0..16 {
                            let color =
                                [red, green, blue].map(|units| _mm256_broadcast_ss(&units[step]));
                            let av = _mm256_and_ps(a_eval(color), abs_mask);
                            let sv = _mm256_and_ps(s_eval(color), abs_mask);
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

                        out.set(col, &finish(a_max, _mm256_mul_ps(a_sum, inv_16), s_max));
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

    /// Sixteen interleaved pixels as one vector per colour channel.
    ///
    /// # Safety
    ///
    /// Caller guarantees AVX2, `channels` is 3 or 4 and `16 * channels`
    /// readable bytes at `from`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn planes_16(from: *const u8, channels: usize) -> [__m128i; 3] {
        // SAFETY: the caller guarantees the bytes; masks are 32 bytes long.
        unsafe {
            let load = |index: usize| _mm_loadu_si128(from.add(index * 16).cast());
            if channels == 3 {
                let chunks = [load(0), load(1), load(2)];
                return RGB_MASKS.map(|masks| {
                    let [a, b, c]: [__m128i; 3] = std::array::from_fn(|i| {
                        _mm_shuffle_epi8(chunks[i], _mm_loadu_si128(masks[i].as_ptr().cast()))
                    });
                    _mm_or_si128(_mm_or_si128(a, b), c)
                });
            }
            let order = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
            let [a, b, c, d]: [__m128i; 4] =
                std::array::from_fn(|i| _mm_shuffle_epi8(load(i), order));
            let (rg_lo, rg_hi) = (_mm_unpacklo_epi32(a, b), _mm_unpacklo_epi32(c, d));
            let (ba_lo, ba_hi) = (_mm_unpackhi_epi32(a, b), _mm_unpackhi_epi32(c, d));
            [
                _mm_unpacklo_epi64(rg_lo, rg_hi),
                _mm_unpackhi_epi64(rg_lo, rg_hi),
                _mm_unpacklo_epi64(ba_lo, ba_hi),
            ]
        }
    }

    /// Whether sixteen rows match `tint` whichever bins their pixels are in,
    /// which spares most blocks of a tinted page the luma of every pixel.
    ///
    /// # Safety
    ///
    /// Caller guarantees AVX2, `channels` is 3 or 4 and `rows` covers
    /// `width * 16 * channels`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn rows_surely_match_tint(
        rows: &[u8],
        width: usize,
        channels: usize,
        tint: &[[i8; 16]; 2],
    ) -> bool {
        let [low, high] = [i8::min, i8::max]
            .map(|pick| tint.map(|side| i32::from(side.into_iter().reduce(pick).unwrap_or(0))));
        let mut limits = [[_mm_setzero_si128(); 2]; 2];
        for side in 0..2 {
            for (limit, tint) in limits[side].iter_mut().zip([low[side], -high[side]]) {
                let Ok(steps) = u8::try_from(TINT_PIXEL_MAX + tint) else {
                    return false;
                };
                *limit = _mm_set1_epi8(steps as i8);
            }
        }
        let zero = _mm_setzero_si128();
        let mut sums = vec![[zero; 2]; width / 16];
        let mut over = zero;
        for row in rows.chunks_exact(width * channels) {
            for (sums, block) in sums.iter_mut().zip(row.chunks_exact(16 * channels)) {
                // SAFETY: `block` is sixteen pixels long.
                let [r, g, b] = unsafe { planes_16(block.as_ptr(), channels) };
                let green = _mm_sad_epu8(g, zero);
                for ((sum, side), [above, below]) in sums.iter_mut().zip([r, b]).zip(limits) {
                    let above = _mm_subs_epu8(_mm_subs_epu8(side, g), above);
                    let below = _mm_subs_epu8(_mm_subs_epu8(g, side), below);
                    over = _mm_or_si128(over, _mm_or_si128(above, below));
                    let cast = _mm_sub_epi64(_mm_sad_epu8(side, zero), green);
                    *sum = _mm_add_epi64(*sum, cast);
                }
            }
        }
        _mm_testz_si128(over, over) == 1
            && sums.iter().all(|sums| {
                (0..2).all(|side| {
                    let sum = _mm_add_epi64(sums[side], _mm_unpackhi_epi64(sums[side], zero));
                    let sum = _mm_cvtsi128_si32(sum);
                    sum - 256 * low[side] <= TINT_BLOCK_LIMIT
                        && sum - 256 * high[side] >= -TINT_BLOCK_LIMIT
                })
            })
    }

    /// # Safety
    ///
    /// Caller guarantees AVX2, `channels` is 3 or 4 and `pixels` covers
    /// `width * height * channels`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn blocks_match_tint(
        pixels: &[u8],
        width: usize,
        height: usize,
        channels: usize,
        tint: &[[i8; 16]; 2],
    ) -> bool {
        // SAFETY: only whole blocks inside the frame are read.
        unsafe {
            let tint = tint.each_ref().map(|t| _mm_loadu_si128(t.as_ptr().cast()));
            // `mangafilters::luma` in 16-bit factors: green's 46871 does not
            // fit, so it is 65536 - 18665.
            let red_green = _mm256_set1_epi32(((-18_665i32) << 16) | 13_933);
            let blue = _mm256_set1_epi32(4_732);
            let round = _mm256_set1_epi32(32_768);
            let green_only = _mm256_set1_epi32(0xffff_0000_u32 as i32);
            let zero = _mm256_setzero_si256();
            let ones = _mm256_set1_epi16(1);
            let limit = _mm256_set1_epi16(TINT_PIXEL_MAX as i16);
            let mut sums = vec![[zero; 2]; width / 16];
            for y in 0..height / 16 * 16 {
                let row = pixels.as_ptr().add(y * width * channels);
                let mut over = zero;
                for (x, sums) in sums.iter_mut().enumerate() {
                    let [r, g, b] = planes_16(row.add(x * 16 * channels), channels)
                        .map(|plane| _mm256_cvtepu8_epi16(plane));
                    let bin = |rg: __m256i, b: __m256i| {
                        let sum = _mm256_add_epi32(
                            _mm256_madd_epi16(rg, red_green),
                            _mm256_and_si256(rg, green_only),
                        );
                        let sum = _mm256_add_epi32(sum, _mm256_madd_epi16(b, blue));
                        _mm256_srli_epi32::<20>(_mm256_add_epi32(sum, round))
                    };
                    let bins = _mm256_packs_epi32(
                        bin(_mm256_unpacklo_epi16(r, g), _mm256_unpacklo_epi16(b, zero)),
                        bin(_mm256_unpackhi_epi16(r, g), _mm256_unpackhi_epi16(b, zero)),
                    );
                    let bins = _mm_packus_epi16(
                        _mm256_castsi256_si128(bins),
                        _mm256_extracti128_si256::<1>(bins),
                    );
                    for ((sum, tint), side) in sums.iter_mut().zip(tint).zip([r, b]) {
                        let expected = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(tint, bins));
                        let offset = _mm256_sub_epi16(_mm256_sub_epi16(side, g), expected);
                        over = _mm256_or_si256(
                            over,
                            _mm256_cmpgt_epi16(_mm256_abs_epi16(offset), limit),
                        );
                        *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(offset, ones));
                    }
                }
                if _mm256_testz_si256(over, over) == 0 {
                    return false;
                }
                if y % 16 == 15 {
                    for sum in sums.as_flattened_mut() {
                        let mut lanes = [0i32; 8];
                        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), *sum);
                        if lanes.iter().sum::<i32>().abs() > TINT_BLOCK_LIMIT {
                            return false;
                        }
                        *sum = zero;
                    }
                }
            }
            true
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
                [skip, scale]: [&[f32]; 2],
                repeats: u64,
                out: &mut [f32],
            ) {
                unsafe {
                    let outputs = OUT_VECS * 8;
                    let count = out.len() / outputs;
                    let mla = $mla;

                    let mut columns = Columns::new(count, repeats);
                    let w_base = weight.as_ptr();
                    let in_base = input.as_ptr();
                    let out_base = out.as_mut_ptr();
                    let skip_base = skip.as_ptr();

                    while let Some(at) = columns.next::<PIXELS>() {
                        let mut acc = [[_mm256_setzero_ps(); OUT_VECS]; PIXELS];
                        for c in 0..inputs {
                            let wp = w_base.add(c * outputs);
                            // Loading each value once keeps the loop bound by
                            // its multiplies instead of its loads.  All of it
                            // has to stay below sixteen registers: one spilled
                            // sum costs more than a smaller step.
                            let w: [__m256; OUT_VECS] =
                                std::array::from_fn(|g| _mm256_loadu_ps(wp.add(g * 8)));
                            for (px, row) in acc.iter_mut().enumerate() {
                                let xv = _mm256_broadcast_ss(&*in_base.add(at[px] * inputs + c));
                                for (sum, &wv) in row.iter_mut().zip(&w) {
                                    *sum = mla(*sum, wv, xv);
                                }
                            }
                        }
                        let zero = _mm256_setzero_ps();
                        for (px, row) in acc.into_iter().enumerate() {
                            let op = out_base.add(at[px] * outputs);
                            let sp = skip_base.add(at[px] * outputs);
                            for (g, a) in row.into_iter().enumerate() {
                                let b = _mm256_loadu_ps(bias.as_ptr().add(g * 8));
                                let sum = _mm256_add_ps(a, b);
                                // `max` keeps its second operand on ties and NaN, as
                                // the scalar `if value < 0.0 { 0.0 } else { value }`.
                                let relu = _mm256_max_ps(zero, sum);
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

    macro_rules! define_depthwise_reflect_3rows {
        ($name:ident, $features:literal, $mla:expr) => {
            /// One row of a 3x3 depthwise convolution from three independent
            /// rows `(top, mid, bot)` with horizontally reflected edges.
            ///
            /// Processes interior pixels 4 horizontally at a time per 8-channel
            /// vector, streaming one pixel load at a time so live registers
            /// stay at 15/16 (zero stack spills on AVX2).
            ///
            /// # Safety
            ///
            /// Caller guarantees the required x86 features, `side >= 2`,
            /// `weight.len() == 9 * VECS * 8`, `bias.len() == VECS * 8`, and
            /// `top`, `mid`, `bot`, `out` all have length `side * VECS * 8`.
            #[target_feature(enable = $features)]
            pub(super) unsafe fn $name<const VECS: usize>(
                [top, mid, bot]: [&[f32]; 3],
                side: usize,
                weight: &[f32],
                bias: &[f32],
                repeats: u64,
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
                    let r0_base = top.as_ptr();
                    let r1_base = mid.as_ptr();
                    let r2_base = bot.as_ptr();
                    let w_base = weight.as_ptr();
                    let row_out = out.as_mut_ptr();

                    let reflect = |at: usize| -> [usize; 3] {
                        let before = if at == 0 { 1 } else { at - 1 };
                        let after = if at + 1 == side { side - 2 } else { at + 1 };
                        [before, at, after]
                    };

                    let rows = [r0_base, r1_base, r2_base];
                    let pixel = |xs: [usize; 3], out_ptr: *mut f32| {
                        let mut acc = bias_v;
                        let mut k = 0usize;
                        for r_ptr in rows {
                            for nx in xs {
                                let p_ptr = r_ptr.add(nx * channels);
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

                    pixel(reflect(0), row_out);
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
                        loop {
                            // The next column to compute, or the end.
                            x += (!repeats >> x).trailing_zeros() as usize;
                            if x + 4 > right_edge {
                                break;
                            }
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
                            if repeats >> x & 1 == 1 {
                                x += 1;
                                continue;
                            }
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

    define_depthwise_reflect_3rows!(depthwise_reflect_3rows, "avx2", |acc, a, b| {
        _mm256_add_ps(acc, _mm256_mul_ps(a, b))
    });
    #[cfg(feature = "fma")]
    define_depthwise_reflect_3rows!(depthwise_reflect_3rows_fma, "avx2,fma", |acc, a, b| {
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

    /// Update per-channel `max` and running `sum` over one freshly-written row
    /// while it is still hot in L1d, preserving ascending pixel order.
    ///
    /// # Safety
    ///
    /// Caller guarantees AVX2, `max.len() == sum.len() == VECS * 8`, and
    /// `row.len()` is a multiple of `VECS * 8`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn max_sum_row<const VECS: usize>(
        row: &[f32],
        max: &mut [f32],
        sum: &mut [f32],
    ) {
        let channels = VECS * 8;
        let pixels = row.len() / channels;
        let mut max_v = [_mm256_setzero_ps(); VECS];
        let mut sum_v = [_mm256_setzero_ps(); VECS];
        for g in 0..VECS {
            unsafe {
                max_v[g] = _mm256_loadu_ps(max.as_ptr().add(g * 8));
                sum_v[g] = _mm256_loadu_ps(sum.as_ptr().add(g * 8));
            }
        }
        let mut ptr = row.as_ptr();
        for _ in 0..pixels {
            for g in 0..VECS {
                let v = unsafe { _mm256_loadu_ps(ptr.add(g * 8)) };
                max_v[g] = _mm256_max_ps(v, max_v[g]);
                sum_v[g] = _mm256_add_ps(sum_v[g], v);
            }
            ptr = unsafe { ptr.add(channels) };
        }
        for g in 0..VECS {
            unsafe {
                _mm256_storeu_ps(max.as_mut_ptr().add(g * 8), max_v[g]);
                _mm256_storeu_ps(sum.as_mut_ptr().add(g * 8), sum_v[g]);
            }
        }
    }

    /// Vectorized `limit * (d * inv_mhp) / (|d * inv_mhp| + limit)` across a
    /// row of 3-channel differences (24 floats = 8 triples per step).
    ///
    /// # Safety
    ///
    /// Caller guarantees AVX2 and `d.len() == out.len()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn soft_clamp_row(
        d: &[[f32; 3]],
        [m0, m1, m2]: [f32; 3],
        limit: f32,
        out: &mut [[f32; 3]],
    ) {
        let count = d.len() * 3;
        let src = d.as_ptr() as *const f32;
        let dst = out.as_mut_ptr() as *mut f32;
        let lim_v = _mm256_set1_ps(limit);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
        let k0 = _mm256_setr_ps(m0, m1, m2, m0, m1, m2, m0, m1);
        let k1 = _mm256_setr_ps(m2, m0, m1, m2, m0, m1, m2, m0);
        let k2 = _mm256_setr_ps(m1, m2, m0, m1, m2, m0, m1, m2);
        let ks = [k0, k1, k2];

        let mut i = 0usize;
        while i + 24 <= count {
            for (j, &k) in ks.iter().enumerate() {
                unsafe {
                    let v = _mm256_mul_ps(_mm256_loadu_ps(src.add(i + j * 8)), k);
                    let denom = _mm256_add_ps(_mm256_and_ps(v, abs_mask), lim_v);
                    let res = _mm256_div_ps(_mm256_mul_ps(lim_v, v), denom);
                    _mm256_storeu_ps(dst.add(i + j * 8), res);
                }
            }
            i += 24;
        }
        while i < count {
            let m = [m0, m1, m2][i % 3];
            unsafe {
                let v = *src.add(i) * m;
                *dst.add(i) = limit * v / (v.abs() + limit);
            }
            i += 1;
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
                conv_relu_scalar(&x, &w, outputs, inputs, &b, 0, &mut want);
                conv_relu(&x, &w, outputs, inputs, &b, 0, &mut got);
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
                conv_relu_residual_scalar(&x, &w, &b, &skip, &scale, 0, &mut want);
                conv_relu_residual(&x, &w, &b, &skip, &scale, 0, &mut got);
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
            // Up to the widths where a step of eight fits, overlaps and repeats.
            for side in [2usize, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 19] {
                let x = rng.vec(side * side * channels);
                let w = rng.vec(9 * channels);
                let b = rng.vec(channels);
                let mut want_row = vec![0.0; side * channels];
                let mut got_row = vec![0.0; side * channels];
                let row_len = side * channels;
                for y in 0..side {
                    let top_y = if y == 0 { 1 } else { y - 1 };
                    let bot_y = if y + 1 == side { side - 2 } else { y + 1 };
                    let rows = [top_y, y, bot_y].map(|y| &x[y * row_len..(y + 1) * row_len]);
                    depthwise_reflect_3rows(rows, side, &w, &b, 0, &mut got_row);
                    depthwise_reflect_3rows_scalar(rows, side, &w, &b, 0, &mut want_row);
                    for i in 0..want_row.len() {
                        assert_match(
                            got_row[i],
                            want_row[i],
                            &format!("depthwise_3rows c={channels} side={side} y={y} idx={i}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn depthwise_reflect_computes_every_column_not_repeated() {
        const SIDE: usize = 64;
        let mut rng = Stream(0x0f1e_2d3c_4b5a_6978);
        for channels in [16usize, 24] {
            let x = rng.vec(3 * SIDE * channels);
            let rows = [0, 1, 2].map(|y| &x[y * SIDE * channels..][..SIDE * channels]);
            let (w, b) = (rng.vec(9 * channels), rng.vec(channels));
            let mut want = vec![0.0; SIDE * channels];
            depthwise_reflect_3rows_scalar(rows, SIDE, &w, &b, 0, &mut want);
            for repeats in [
                0x2,
                0xff00,
                0x5555_5555_5555_5554,
                !0x8000_0000_0000_0401,
                !1,
            ] {
                let mut got = vec![f32::NAN; SIDE * channels];
                depthwise_reflect_3rows(rows, SIDE, &w, &b, repeats, &mut got);
                for i in (0..got.len()).filter(|i| repeats >> (i / channels) & 1 == 0) {
                    let label = format!("depthwise c={channels} repeats={repeats:x} idx={i}");
                    assert_match(got[i], want[i], &label);
                }
            }
        }
    }

    #[test]
    fn max_sum_row_matches_scalar_bit_for_bit() {
        let mut rng = Stream(0x2468_ace0_1357_9bdf);
        for channels in [16usize, 24, 32, 48] {
            let row = rng.vec(7 * channels);
            let (mut max, mut sum) = (rng.vec(channels), rng.vec(channels));
            let (mut want_max, mut want_sum) = (max.clone(), sum.clone());
            for (i, &value) in row.iter().enumerate() {
                want_max[i % channels] = want_max[i % channels].max(value);
                want_sum[i % channels] += value;
            }
            max_sum_row(&row, &mut max, &mut sum);
            assert_eq!(max, want_max, "c={channels}");
            assert_eq!(sum, want_sum, "c={channels}");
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

        let assert_close = |a: &[f32], b: &[f32], label: &str| {
            for i in 0..a.len() {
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

            // A run of flat blocks, black first, broken by one odd pixel in
            // each row of a block in turn.  Alpha is not part of the colour.
            let flat = [[0u8; 3], [0; 3], [90, 80, 70], [90, 80, 70], [90, 80, 70]];
            for odd_row in 0..4 {
                let width = flat.len() * 4;
                let mut frame = vec![0u8; width * 4 * channels];
                for (i, p) in frame.chunks_exact_mut(channels).enumerate() {
                    p[..3].copy_from_slice(&flat[i % width / 4]);
                    p[3..].fill(i as u8);
                }
                frame[(odd_row * width + 13) * channels + 2] += 1;
                let mut row = super::super::backbones::Blocks::default();
                row.resize(flat.len());
                let out = row.row_mut(0..flat.len());
                stem_row(&frame, width, channels, 0, 0, &stem_a, &stem_b, out);
                for i in 0..flat.len() {
                    let (got, x) = (row.block(i), i * 4);
                    let want = stem_block_scalar(&frame, width, channels, x, 0, &stem_a, &stem_b);
                    assert_eq!(got.facts, want.facts, "block {i}, odd row {odd_row}");
                    assert_close(&got.avx8, &want.avx8, "run avx8");
                    assert_close(&got.struct_max, &want.struct_max, "run struct_max");
                }
            }

            // A run of one textured block, broken by an odd pixel, next to one
            // with the same pixels in another order.
            let texture = |x: usize, y: usize| ((x % 4 * 5 + y * 3) * 11 % 97) as u8;
            let width = 6 * 4;
            let mut frame = vec![0u8; width * 4 * channels];
            for (i, p) in frame.chunks_exact_mut(channels).enumerate() {
                let (x, y) = (i % width, i / width);
                let value = texture(x, if x < 16 { y } else { 3 - y });
                p[..3].copy_from_slice(&[value, value / 2, 200 - value]);
                p[3..].fill(i as u8);
            }
            frame[(2 * width + 9) * channels + 1] ^= 1;
            let mut row = super::super::backbones::Blocks::default();
            row.resize(6);
            let out = row.row_mut(0..6);
            stem_row(&frame, width, channels, 0, 0, &stem_a, &stem_b, out);
            for i in 0..6 {
                let want = stem_block_scalar(&frame, width, channels, i * 4, 0, &stem_a, &stem_b);
                let got = row.block(i);
                assert_eq!(got.facts, want.facts, "textured block {i}");
                assert_close(&got.avx8, &want.avx8, "texture avx8");
                assert_close(&got.avx8_mean, &want.avx8_mean, "texture avx8_mean");
                assert_close(&got.struct_max, &want.struct_max, "texture struct_max");
            }

            // Gray and tinted blocks, over greens where the stems keep their
            // signs and where they do not.
            for tint in [[0i32, 0], [9, -14]] {
                for (base, spread) in [(20, 1), (20, 14), (100, 9), (230, 1)] {
                    let mut frame = vec![0u8; 8 * 8 * channels];
                    for (i, p) in frame.chunks_exact_mut(channels).enumerate() {
                        let green = base + (i * 7 % 16) as i32 * spread / 14;
                        p[..3].copy_from_slice(
                            &[green + tint[0], green, green + tint[1]].map(|v| v as u8),
                        );
                    }
                    let want = stem_block_scalar(&frame, 8, channels, 1, 2, &stem_a, &stem_b);
                    let got = stem_block(&frame, 8, channels, 1, 2, &stem_a, &stem_b);
                    assert_eq!(got.facts, want.facts);
                    assert!(got.facts.solid.is_none());
                    assert_close(&got.avx8, &want.avx8, "line avx8");
                    assert_close(&got.avx8_mean, &want.avx8_mean, "line avx8_mean");
                    assert_close(&got.struct_max, &want.struct_max, "line struct_max");
                }
            }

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
            assert_eq!(got.facts, want.facts);
            assert_close(&got.avx8, &want.avx8, "avx8");
            assert_close(&got.avx8_mean, &want.avx8_mean, "avx8_mean");
            assert_close(&got.struct_max, &want.struct_max, "struct_max");
        }
    }
}
