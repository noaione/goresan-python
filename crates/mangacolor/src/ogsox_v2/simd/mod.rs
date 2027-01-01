//! SIMD kernels for OGSOX v2 convolutions.
//!
//! Every kernel keeps exact ascending reduction order without fused
//! multiply-add by default so outputs match the scalar loops bit for bit;
//! enabling the `fma` feature switches `ogsox_v2` convs to fused multiply-add.

mod quant;
#[cfg(test)]
mod tests;

#[cfg(target_arch = "x86_64")]
pub(super) mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;

#[cfg(target_arch = "aarch64")]
use quant::I16_QMAX;
pub(super) use quant::{
    JointStemQ13, Q_STACK_CAP, QUANT_OFF_SAFE_MAX, QuantI8, QuantI16, QuantRefs, conv_relu_i8,
    conv_relu_i16, conv_relu_i16_prequant, conv_relu_residual_i8_with_bounds,
    fast_mode_is_quantized,
};

use crate::math::{dense_transposed, relu_in_place};

use super::backbones::{
    BlockRowMut, Facts, HIGH_PASS_UNIT, INV_4080, LUMA, SOFT_CLAMP, Stem, StemBlock, TILE_BLOCKS,
    VECTOR, fresh, soft_clamp,
};
use super::gray::{blocks_match_tint_scalar, is_low_chroma_scalar};

/// Empty skip/scale slices for the non-residual call shape.
const NO_RESIDUAL: [&[f32]; 2] = [&[], &[]];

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
    joint_q13: Option<&JointStemQ13>,
    mut out: BlockRowMut<'_>,
) {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        // SAFETY: `Page::padded` guarantees each block is in bounds and NEON is
        // part of aarch64.
        unsafe {
            neon::stem_row(
                pixels,
                width,
                channels,
                x,
                y,
                avx8_stem,
                struct_stem,
                joint_q13,
                out,
            );
        }
        return;
    }
    let _ = joint_q13;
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

/// Reduce a row of 4x4 blocks into integer facts only, without the float
/// stem projections.
pub(super) fn stem_ints_row(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
    out: &mut [Facts],
) {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        // SAFETY: `Page::padded` guarantees each block is in bounds and NEON is
        // part of aarch64.
        unsafe {
            neon::stem_ints_row(pixels, width, channels, x, y, out);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if (channels == 3 || channels == 4) && is_x86_feature_detected!("avx2") {
        // SAFETY: `Page::padded` guarantees each block is in bounds and AVX2
        // was detected above.
        unsafe { avx2::stem_ints_row(pixels, width, channels, x, y, out) };
        return;
    }
    stem_ints_row_scalar(pixels, width, channels, x, y, out);
}

/// Scalar fallback for integer-only stem reduction.
fn stem_ints_row_scalar(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
    out: &mut [Facts],
) {
    for (col, out) in out.iter_mut().enumerate() {
        let x = x + col * 4;
        let mut block = [[0u8; 3]; 16];
        for (dy, row) in block.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let start = ((y + dy) * width + x) * channels;
            for (dst, px) in row
                .iter_mut()
                .zip(pixels[start..][..4 * channels].chunks_exact(channels))
            {
                *dst = [px[0], px[1], px[2]];
            }
        }
        let first = block[0];
        if block.iter().all(|&px| px == first) {
            *out = Facts::solid(first);
            continue;
        }
        let difference = |px: [u8; 3]| {
            let [r, g, b] = px.map(i16::from);
            [r - g, g - b, r - b]
        };
        let mut sums = [0i16; 3];
        let mut green = (u8::MAX, u8::MIN);
        let mut quarters = [[(i16::MIN, i16::MAX); 3]; 4];
        let (mut max_d, mut min_d, mut quarter_mid) = ([i16::MIN; 3], [i16::MAX; 3], [0; 3]);
        for (index, &px) in block.iter().enumerate() {
            let quarter = &mut quarters[index / 8 * 2 + index % 4 / 2];
            for ((sum, value), ((hi, lo), d)) in sums
                .iter_mut()
                .zip(px)
                .zip(quarter.iter_mut().zip(difference(px)))
            {
                *sum += i16::from(value);
                *hi = (*hi).max(d);
                *lo = (*lo).min(d);
            }
            green = (green.0.min(px[1]), green.1.max(px[1]));
        }
        for quarter in quarters {
            for (i, (hi, lo)) in quarter.into_iter().enumerate() {
                max_d[i] = max_d[i].max(hi);
                min_d[i] = min_d[i].min(lo);
                quarter_mid[i] = quarter_mid[i].max((hi + lo).abs());
            }
        }
        *out = Facts {
            small: [sums, max_d, min_d, quarter_mid],
            solid: None,
            green_range: green.1 - green.0,
        };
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
        None,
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
                        NO_RESIDUAL,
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
                        NO_RESIDUAL,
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
                        NO_RESIDUAL,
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
                        NO_RESIDUAL,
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
                            NO_RESIDUAL,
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
                        NO_RESIDUAL,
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
                            NO_RESIDUAL,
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
                        NO_RESIDUAL,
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
                            NO_RESIDUAL,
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
                        NO_RESIDUAL,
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
                            NO_RESIDUAL,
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
                        NO_RESIDUAL,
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

/// Per-feature mean, maximum and minimum over head patch vectors.
pub(super) fn head_patch_stats(
    patches: &[[f32; VECTOR]],
    out_mean: &mut [f32; VECTOR],
    out_max: &mut [f32; VECTOR],
    out_min: &mut [f32; VECTOR],
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of aarch64; patches is non-empty.
        unsafe { neon::head_patch_stats(patches, out_mean, out_max, out_min) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let first = &patches[0];
        out_mean.copy_from_slice(first);
        out_max.copy_from_slice(first);
        out_min.copy_from_slice(first);
        for p in &patches[1..] {
            for d in 0..VECTOR {
                let v = p[d];
                out_mean[d] += v;
                out_max[d] = out_max[d].max(v);
                out_min[d] = out_min[d].min(v);
            }
        }
        let inv = 1.0 / patches.len() as f32;
        for v in out_mean.iter_mut() {
            *v *= inv;
        }
    }
}

/// Per-feature LSE exponential accumulation over head patch vectors.
pub(super) fn head_lse_exp_sum(
    patches: &[[f32; VECTOR]],
    alpha: &[f32; VECTOR],
    x_ext: &[f32; VECTOR],
    out: &mut [f32; VECTOR],
) {
    out.fill(0.0);
    for p in patches {
        add_exp_row(p, alpha, x_ext, out);
    }
}

/// Add `e^(alpha * (row - extreme))` to `sum`, no power being above zero.
pub(super) fn add_exp_row(row: &[f32], alpha: &[f32], extreme: &[f32], sum: &mut [f32]) {
    assert_eq!([row.len(), alpha.len(), extreme.len()], [sum.len(); 3]);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected.
        unsafe { avx2::add_exp_row(row, alpha, extreme, sum) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of aarch64.
        return unsafe { neon::add_exp_row(row, alpha, extreme, sum) };
    }
    #[allow(unreachable_code)]
    for d in 0..sum.len() {
        sum[d] += (alpha[d] * (row[d] - extreme[d])).min(0.0).exp();
    }
}

pub(super) fn silu_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && let (values, []) = values.as_chunks_mut::<8>()
    {
        // SAFETY: AVX2 was detected.
        unsafe { avx2::silu_in_place(values) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if let (values, []) = values.as_chunks_mut::<4>() {
        // SAFETY: NEON is part of aarch64.
        unsafe { neon::silu_in_place(values) };
        return;
    }
    for value in values {
        *value /= 1.0 + (-*value).exp();
    }
}

/// What `Moments` adds up over a row of 64 blocks.
#[derive(Debug, PartialEq)]
pub(super) struct RowMoments {
    /// Of `(r, g, b, r - g, g - b, r - b)`, from the pixel sums of each block.
    pub sums: [i32; 6],
    pub squares: [i32; 6],
    /// Of `max_d - min_d`.
    pub ranges: [i16; 3],
    /// The largest `|d|` of a pixel.
    pub chroma: i16,
    /// A bit for each block with the same facts as the one to its left.
    pub repeats: u64,
}

pub(super) fn moments_row(facts: &[Facts]) -> RowMoments {
    let facts = facts.as_array().expect("a row of a tile");
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected.
        return unsafe { avx2::moments_row(facts) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of aarch64.
        return unsafe { neon::moments_row(facts) };
    }
    #[allow(unreachable_code)]
    moments_row_portable(facts)
}

fn moments_row_portable(facts: &[Facts; TILE_BLOCKS]) -> RowMoments {
    // One plane per value, so the sums vectorize.
    let mut planes = [[0i16; TILE_BLOCKS]; 6];
    // 64 ranges of at most 510 fit in `i16`.
    let mut ranges = [0i16; 3];
    let mut chroma = 0;
    for (x, facts) in facts.iter().enumerate() {
        let [[red, green, blue], max_d, min_d, _] = facts.small;
        let values = [red, green, blue, red - green, green - blue, red - blue];
        for (plane, value) in planes.iter_mut().zip(values) {
            plane[x] = value;
        }
        for i in 0..3 {
            ranges[i] += max_d[i] - min_d[i];
            chroma = chroma.max(max_d[i].abs()).max(min_d[i].abs());
        }
    }
    // 64 squares of at most 4080 fit in `i32`.
    let totals = planes.each_ref().map(sum_squares_i16);
    RowMoments {
        sums: totals.map(|(sum, _)| sum),
        squares: totals.map(|(_, square)| square),
        ranges,
        chroma,
        repeats: (1..TILE_BLOCKS)
            .filter(|&x| facts[x] == facts[x - 1])
            .fold(0, |bits, x| bits | 1 << x),
    }
}

/// One row of the separable integer high-pass distance over 64 blocks.
pub(super) fn high_pass_row(
    above: &[i32],
    here: &[i32],
    below: &[i32],
    inside: i32,
    out: &mut [i32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of aarch64; the kernel validates row lengths.
        unsafe { neon::high_pass_row(above, here, below, inside, out) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected; the kernel validates row lengths.
        unsafe { avx2::high_pass_row(above, here, below, inside, out) };
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let column: Vec<i32> = above
            .iter()
            .zip(here)
            .zip(below)
            .map(|((&a, &h), &b)| a + h + b)
            .collect();
        let rows = inside / 3;
        let distance = |i: usize, count: i32| {
            let sum = column[i] + column[i + 3] + column[i + 6];
            (count * here[i + 3] - sum).abs() * (36 / count)
        };
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = distance(i, inside);
        }
        let edge_count = rows * 2;
        for i in [0, 1, 2, out.len() - 3, out.len() - 2, out.len() - 1] {
            out[i] = distance(i, edge_count);
        }
    }
}

/// Exact sum and sum of squares of a 64-block `i16` plane.
fn sum_squares_i16(data: &[i16; 64]) -> (i32, i32) {
    data.iter().fold((0, 0), |(sum, squares), &value| {
        let value = i32::from(value);
        (sum + value, squares + value * value)
    })
}

/// Per-channel maximum and mean over `data` when a SIMD kernel covers
/// `max.len()`.
pub(super) fn max_mean(data: &[f32], max: &mut [f32], mean: &mut [f32]) -> bool {
    let channels = max.len();
    if mean.len() != channels || !data.len().is_multiple_of(channels) || data.is_empty() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(channels, 16 | 24 | 32 | 48) && is_x86_feature_detected!("avx2") {
        // SAFETY: slice lengths were verified above and AVX2 was detected.
        return unsafe {
            match channels {
                16 => avx2::max_mean::<2>(data, max, mean),
                24 => avx2::max_mean::<3>(data, max, mean),
                32 => avx2::max_mean::<4>(data, max, mean),
                48 => avx2::max_mean::<6>(data, max, mean),
                _ => unreachable!(),
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(channels, 16 | 24 | 32 | 48) {
        // SAFETY: NEON is part of aarch64 and slice lengths were checked above.
        return unsafe {
            match channels {
                16 => neon::max_mean::<4>(data, max, mean),
                24 => neon::max_mean::<6>(data, max, mean),
                32 => neon::max_mean::<8>(data, max, mean),
                48 => neon::max_mean::<12>(data, max, mean),
                _ => unreachable!(),
            }
        };
    }
    false
}

/// Per-channel population standard deviation over `data` when a SIMD kernel
/// covers `mean.len()`.
pub(super) fn deviation(data: &[f32], mean: &[f32], out: &mut [f32]) -> bool {
    let channels = mean.len();
    if out.len() != channels || !data.len().is_multiple_of(channels) || data.is_empty() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(channels, 16 | 24 | 32 | 48) && is_x86_feature_detected!("avx2") {
        // SAFETY: slice lengths were verified above and AVX2 was detected.
        return unsafe {
            match channels {
                16 => avx2::deviation::<2>(data, mean, out),
                24 => avx2::deviation::<3>(data, mean, out),
                32 => avx2::deviation::<4>(data, mean, out),
                48 => avx2::deviation::<6>(data, mean, out),
                _ => unreachable!(),
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(channels, 16 | 24 | 32 | 48) {
        // SAFETY: NEON is part of aarch64 and slice lengths were checked above.
        return unsafe {
            match channels {
                16 => neon::deviation::<4>(data, mean, out),
                24 => neon::deviation::<6>(data, mean, out),
                32 => neon::deviation::<8>(data, mean, out),
                48 => neon::deviation::<12>(data, mean, out),
                _ => unreachable!(),
            }
        };
    }
    false
}

/// Per-channel mean of the `k` largest values.
pub(super) fn top_mean(data: &[f32], channels: usize, k: usize, out: &mut [f32]) -> bool {
    if !matches!(channels, 16 | 24 | 32 | 48) || !matches!(k, 4 | 8) {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of aarch64 and lengths were checked above.
        return unsafe {
            match k {
                4 => neon::top_mean::<4>(data, channels, out),
                8 => neon::top_mean::<8>(data, channels, out),
                _ => unreachable!(),
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && out.len() == channels
        && data.len().is_multiple_of(channels)
    {
        // SAFETY: AVX2 was detected and lengths were checked above.
        unsafe {
            match k {
                4 => avx2::top_mean::<4>(data, out),
                _ => avx2::top_mean::<8>(data, out),
            }
        }
        return true;
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (data, out);
    #[allow(unreachable_code)]
    false
}

/// Multiply a row by a uniform factor in place.
pub(super) fn scale_row(data: &mut [f32], factor: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of aarch64; the kernel handles the tail.
        unsafe { neon::scale_row(data, factor) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for value in data {
            *value *= factor;
        }
    }
}

/// Add every `size` pixels of `row` to one pixel of `out`.
pub(super) fn pool_row(row: &[f32], size: usize, channels: usize, out: &mut [f32]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of aarch64; the kernel validates the shapes.
        unsafe { neon::pool_row(row, size, channels, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected, and the kernel stops at the shorter
            // of the two slices.
            unsafe {
                match channels {
                    16 => avx2::pool_row::<2>(row, size, out),
                    24 => avx2::pool_row::<3>(row, size, out),
                    32 => avx2::pool_row::<4>(row, size, out),
                    48 => avx2::pool_row::<6>(row, size, out),
                    _ => return false,
                }
            }
            return true;
        }
        let _ = (row, size, channels, out);
        false
    }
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
                        avx2::depthwise_reflect_3rows_fma::<2, false>(
                            rows, side, weight, bias, repeats, out,
                        );
                        return;
                    }
                    avx2::depthwise_reflect_3rows::<2, false>(
                        rows, side, weight, bias, repeats, out,
                    );
                    return;
                }
                24 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_3rows_fma::<3, false>(
                            rows, side, weight, bias, repeats, out,
                        );
                        return;
                    }
                    avx2::depthwise_reflect_3rows::<3, false>(
                        rows, side, weight, bias, repeats, out,
                    );
                    return;
                }
                32 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_3rows_fma::<4, false>(
                            rows, side, weight, bias, repeats, out,
                        );
                        return;
                    }
                    avx2::depthwise_reflect_3rows::<4, false>(
                        rows, side, weight, bias, repeats, out,
                    );
                    return;
                }
                48 => {
                    #[cfg(feature = "fma")]
                    if has_fma {
                        avx2::depthwise_reflect_3rows_fma::<6, false>(
                            rows, side, weight, bias, repeats, out,
                        );
                        return;
                    }
                    avx2::depthwise_reflect_3rows::<6, false>(
                        rows, side, weight, bias, repeats, out,
                    );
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

/// One row of a bias-free depthwise 3x3 convolution plus its row min/max,
/// fused so dynamic INT8 quantization does not need another scan.
pub(super) fn depthwise_reflect_3rows_no_bias_range(
    rows: [&[f32]; 3],
    side: usize,
    weight: &[f32],
    repeats: u64,
    out: &mut [f32],
) -> Option<(f32, f32)> {
    let channels = weight.len() / 9;
    let row_len = side * channels;
    assert!(side >= 2);
    assert_eq!(weight.len(), 9 * channels);
    assert!(rows.iter().all(|row| row.len() == row_len));
    assert_eq!(out.len(), row_len);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice lengths and `side >= 2` were checked above, and NEON
        // is part of the aarch64 baseline.
        unsafe {
            match channels {
                16 => {
                    return Some(neon::depthwise_reflect_3rows_no_bias_range::<4>(
                        rows, side, weight, repeats, out,
                    ));
                }
                24 => {
                    return Some(neon::depthwise_reflect_3rows_no_bias_range::<6>(
                        rows, side, weight, repeats, out,
                    ));
                }
                32 => {
                    return Some(neon::depthwise_reflect_3rows_no_bias_range::<8>(
                        rows, side, weight, repeats, out,
                    ));
                }
                48 => {
                    return Some(neon::depthwise_reflect_3rows_no_bias_range::<12>(
                        rows, side, weight, repeats, out,
                    ));
                }
                _ => {}
            }
        }
    }
    #[cfg(all(target_arch = "x86_64", feature = "fma"))]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        use avx2::depthwise_reflect_3rows_fma as depthwise;
        // SAFETY: slice lengths and `side >= 2` were checked above, and AVX2
        // and FMA were detected.
        unsafe {
            match channels {
                16 => return Some(depthwise::<2, true>(rows, side, weight, &[], repeats, out)),
                24 => return Some(depthwise::<3, true>(rows, side, weight, &[], repeats, out)),
                32 => return Some(depthwise::<4, true>(rows, side, weight, &[], repeats, out)),
                48 => return Some(depthwise::<6, true>(rows, side, weight, &[], repeats, out)),
                _ => {}
            }
        }
    }
    depthwise_reflect_3rows_no_bias(rows, side, weight, repeats, out);
    None
}

/// One row of a depthwise 3x3 convolution without its bias, already folded
/// into the following pointwise bias.
pub(super) fn depthwise_reflect_3rows_no_bias(
    rows: [&[f32]; 3],
    side: usize,
    weight: &[f32],
    repeats: u64,
    out: &mut [f32],
) {
    let channels = weight.len() / 9;
    let row_len = side * channels;
    assert!(side >= 2);
    assert_eq!(weight.len(), 9 * channels);
    assert!(rows.iter().all(|row| row.len() == row_len));
    assert_eq!(out.len(), row_len);

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice lengths and `side >= 2` were checked above, and NEON
        // is part of the aarch64 baseline.
        unsafe {
            match channels {
                16 => {
                    return neon::depthwise_reflect_3rows_no_bias::<4>(
                        rows, side, weight, repeats, out,
                    );
                }
                24 => {
                    return neon::depthwise_reflect_3rows_no_bias::<6>(
                        rows, side, weight, repeats, out,
                    );
                }
                32 => {
                    return neon::depthwise_reflect_3rows_no_bias::<8>(
                        rows, side, weight, repeats, out,
                    );
                }
                48 => {
                    return neon::depthwise_reflect_3rows_no_bias::<12>(
                        rows, side, weight, repeats, out,
                    );
                }
                _ => {}
            }
        }
    }
    let zeros = [0.0f32; 48];
    assert!(channels <= zeros.len());
    depthwise_reflect_3rows(rows, side, weight, &zeros[..channels], repeats, out);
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

/// Fill the 29 Stage-1 inputs of `struct_v2` for the blocks not in `repeats`.
/// `inv_deviation` scales the channel differences in `d` before their clamp.
pub(super) fn struct_inputs_row(
    facts: &[Facts],
    struct_max: &[[f32; 8]],
    d: &[i32],
    high_pass: &[i32],
    inv_deviation: [f32; 3],
    repeats: u64,
    out: &mut [f32],
) {
    let count = facts.len();
    assert_eq!(struct_max.len(), count);
    assert_eq!([d.len(), high_pass.len()], [count * 3; 2]);
    assert_eq!(out.len(), count * 29);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected and slice lengths were checked above.
        unsafe {
            avx2::struct_inputs_row(facts, struct_max, d, high_pass, inv_deviation, repeats, out);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of aarch64 and slice lengths were checked above.
        return unsafe {
            neon::struct_inputs_row(facts, struct_max, d, high_pass, inv_deviation, repeats, out)
        };
    }
    #[allow(unreachable_code)]
    struct_inputs_row_scalar(facts, struct_max, d, high_pass, inv_deviation, repeats, out);
}

fn struct_inputs_row_scalar(
    facts: &[Facts],
    struct_max: &[[f32; 8]],
    d: &[i32],
    high_pass: &[i32],
    inv_deviation: [f32; 3],
    repeats: u64,
    out: &mut [f32],
) {
    let (d, high_pass) = (d.as_chunks::<3>().0, high_pass.as_chunks::<3>().0);
    for x in fresh(repeats, facts.len()) {
        let out = &mut out[x * 29..][..29];
        let scaled = facts[x].scaled();
        let luma = LUMA[0] * scaled[0] + LUMA[1] * scaled[1] + LUMA[2] * scaled[2];
        out[..12].copy_from_slice(&scaled);
        for i in 0..3 {
            let d = d[x][i] as f32 * INV_4080;
            out[12 + i] = d * luma;
            out[15 + i] = high_pass[x][i] as f32 * HIGH_PASS_UNIT;
            out[18 + i] = soft_clamp(d * inv_deviation[i], SOFT_CLAMP);
        }
        out[21..].copy_from_slice(&struct_max[x]);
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
        // `TINT_MAX` keeps every cast this small, but the tables need it.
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
        // `TINT_MAX` keeps every cast this small, but the tables need it.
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
