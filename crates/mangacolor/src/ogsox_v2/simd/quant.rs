//! Per-channel INT8 weight packing for the residual pointwise convolutions.

/// Maximum `|(-x_min) * inv_scale|` accepted by single-FMA quantization.
pub(crate) const QUANT_OFF_SAFE_MAX: f32 = 1_048_576.0;
/// Most elements in one row of at most 64 blocks of 48 channels.
pub(crate) const Q_STACK_CAP: usize = 64 * 48;

/// Symmetric per-output-channel `i8` weights pre-packed for four-input dot
/// products (`dotprod`, `vpmaddubsw`, `vpdpbusd`).  Entries of `weight` are
/// `(c_in, c_out)`.
#[derive(Debug, Clone)]
pub(crate) struct QuantI8 {
    pub(crate) w_packed: Box<[i8]>,
    pub(crate) w_scale: Box<[f32]>,
    pub(crate) w_col_sum_scaled: Box<[f32]>,
}

impl QuantI8 {
    pub(crate) fn from_weight_io(weight: &[f32], c_in: usize, c_out: usize) -> Self {
        assert!(c_in > 0 && c_in.is_multiple_of(8));
        assert!(c_out > 0 && c_out.is_multiple_of(8));
        let len = c_in * c_out;
        assert!(weight.len() >= len);
        let mut q = vec![0i8; len];
        let mut scale = vec![0.0f32; c_out];
        let mut col_sum_scaled = vec![0.0f32; c_out];
        for co in 0..c_out {
            let mut amax = 0.0f32;
            for ci in 0..c_in {
                amax = amax.max(weight[ci * c_out + co].abs());
            }
            // `vpmaddubsw` adds two `u8 * i8` products in an `i16`.  Weights of
            // one sign that add up to at most 127 before rounding are at most
            // 128 after it, and 255 * 128 still fits.
            #[cfg(target_arch = "x86_64")]
            for ci in (0..c_in).step_by(2) {
                let pair = [ci, ci + 1].map(|ci| weight[ci * c_out + co]);
                amax = amax
                    .max(pair.iter().map(|w| w.max(0.0)).sum())
                    .max(pair.iter().map(|w| (-w).max(0.0)).sum());
            }
            if amax > 0.0 {
                let sc = amax / 127.0;
                let inv = 127.0 / amax;
                scale[co] = sc;
                let mut sum = 0i32;
                for ci in 0..c_in {
                    let value = (weight[ci * c_out + co] * inv).round().clamp(-127.0, 127.0) as i8;
                    q[ci * c_out + co] = value;
                    sum += i32::from(value);
                }
                col_sum_scaled[co] = sum as f32 * sc;
            }
        }
        let n_k4 = c_in / 4;
        let mut packed = vec![0i8; len];
        {
            let n_j4 = c_out / 4;
            for k4 in 0..n_k4 {
                for j in 0..n_j4 {
                    let base = (k4 * n_j4 + j) * 16;
                    for lane in 0..4 {
                        let co = j * 4 + lane;
                        for k in 0..4 {
                            let ci = k4 * 4 + k;
                            packed[base + lane * 4 + k] = q[ci * c_out + co];
                        }
                    }
                }
            }
        }
        Self {
            w_packed: packed.into_boxed_slice(),
            w_scale: scale.into_boxed_slice(),
            w_col_sum_scaled: col_sum_scaled.into_boxed_slice(),
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

/// 256-bit VNNI, which some CPUs without AVX-VNNI have through AVX-512.
#[cfg(target_arch = "x86_64")]
fn has_avx512_vnni() -> bool {
    std::is_x86_feature_detected!("avx512vnni") && std::is_x86_feature_detected!("avx512vl")
}

/// Whether [`Mode::Fast`](super::super::backbones::Mode) quantizes here, so
/// that borderline scores need the exact kernels.
pub(crate) fn fast_mode_is_quantized() -> bool {
    #[cfg(target_arch = "x86_64")]
    return has_avx2_fma();
    #[cfg(not(target_arch = "x86_64"))]
    cfg!(target_arch = "aarch64")
}

/// The fastest `u8 x i8` kernel for a shape.  They agree bit for bit.
#[cfg(target_arch = "x86_64")]
macro_rules! conv_u8i8 {
    ($($shape:literal),*) => {
        if has_avx512_vnni() {
            super::avx2::conv_relu_u8i8_vnni::<$($shape),*>
        } else {
            super::avx2::conv_relu_u8i8::<$($shape),*>
        }
    };
}

/// `out = skip + scale * relu(bias + quant(input) * pw_q)` over one row,
/// with optional already-known row min/max (fused into depthwise), without
/// which `input` must be filled in for the columns in `repeats` too. Returns
/// `false` when no INT8 kernel handled the row and the caller should use exact
/// float32 instead.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_relu_residual_i8_with_bounds(
    input: &[f32],
    bias: &[f32],
    skip: &[f32],
    scale: &[f32],
    repeats: u64,
    quant: &QuantI8,
    bounds: Option<(f32, f32)>,
    out: &mut [f32],
) -> bool {
    let channels = scale.len();
    assert_eq!(bias.len(), channels);
    assert_eq!(skip.len(), out.len());
    let count = input.len() / channels;
    assert_eq!(input.len(), count * channels);
    assert_eq!(out.len(), count * channels);
    assert_eq!(quant.w_packed.len(), channels * channels);
    assert_eq!(quant.w_scale.len(), channels);
    assert_eq!(quant.w_col_sum_scaled.len(), channels);
    let refs = QuantRefs {
        w_packed: &quant.w_packed,
        w_scale: &quant.w_scale,
        w_col_sum_scaled: &quant.w_col_sum_scaled,
    };
    #[cfg(target_arch = "aarch64")]
    if matches!(channels, 16 | 24 | 32 | 48) && std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: dotprod was detected and slice lengths were checked above.
        return unsafe {
            match channels {
                16 => super::neon::conv_relu_residual_i8::<4, 4>(
                    input, bias, skip, scale, repeats, refs, bounds, out,
                ),
                24 => super::neon::conv_relu_residual_i8::<6, 4>(
                    input, bias, skip, scale, repeats, refs, bounds, out,
                ),
                32 => super::neon::conv_relu_residual_i8::<8, 2>(
                    input, bias, skip, scale, repeats, refs, bounds, out,
                ),
                48 => super::neon::conv_relu_residual_i8::<12, 2>(
                    input, bias, skip, scale, repeats, refs, bounds, out,
                ),
                _ => unreachable!(),
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let residual = [skip, scale];
        // SAFETY: the features were detected and slice lengths were checked above.
        return unsafe {
            match channels {
                16 => conv_u8i8!(4, 2, 4, true)(input, bias, residual, repeats, refs, bounds, out),
                24 => conv_u8i8!(6, 3, 3, true)(input, bias, residual, repeats, refs, bounds, out),
                32 => conv_u8i8!(8, 4, 2, true)(input, bias, residual, repeats, refs, bounds, out),
                48 => conv_u8i8!(12, 6, 2, true)(input, bias, residual, repeats, refs, bounds, out),
                _ => false,
            }
        };
    }
    let _ = (refs, bounds);
    false
}

/// Largest magnitude of symmetrically quantized `i16` values.  With at most
/// 29 inputs, `QMAX * QMAX * 29` still fits in `i32`.
pub(crate) const I16_QMAX: f32 = 8191.0;

/// Symmetric per-output-channel `i16` weights for the stem projections.
#[derive(Debug, Clone)]
pub(crate) struct QuantI16 {
    pub(crate) w: Box<[i16]>,
    /// `w` with each two inputs side by side, as `vpmaddwd` reads them, and a
    /// zero beside an odd last one.
    #[cfg(target_arch = "x86_64")]
    pub(crate) w_pairs: Box<[i16]>,
    pub(crate) w_scale: Box<[f32]>,
}

impl QuantI16 {
    pub(crate) fn from_weight_io(weight: &[f32], c_in: usize, c_out: usize) -> Self {
        assert!(c_in > 0 && c_out > 0 && c_out.is_multiple_of(8));
        let len = c_in * c_out;
        assert!(weight.len() >= len);
        let mut w = vec![0i16; len];
        let mut w_scale = vec![0.0f32; c_out];
        for co in 0..c_out {
            let mut amax = 0.0f32;
            for ci in 0..c_in {
                amax = amax.max(weight[ci * c_out + co].abs());
            }
            if amax > 0.0 {
                let scale = amax / I16_QMAX;
                let inv = I16_QMAX / amax;
                w_scale[co] = scale;
                for ci in 0..c_in {
                    w[ci * c_out + co] = (weight[ci * c_out + co] * inv)
                        .round()
                        .clamp(-I16_QMAX, I16_QMAX) as i16;
                }
            }
        }
        Self {
            #[cfg(target_arch = "x86_64")]
            w_pairs: (0..c_in.next_multiple_of(2) * c_out)
                .map(|i| {
                    let ci = i / (2 * c_out) * 2 + i % 2;
                    let co = i % (2 * c_out) / 2;
                    w.get(ci * c_out + co).copied().unwrap_or(0)
                })
                .collect(),
            w: w.into_boxed_slice(),
            w_scale: w_scale.into_boxed_slice(),
        }
    }
}

const STEM_Q13_SCALE: f32 = 8192.0;
const STEM_Q13_WEIGHT_SCALE: f32 = STEM_Q13_SCALE * (256.0 / 255.0);
const STEM_Q13_MAX_ABS_SUM: f32 = 3.5;

/// Packed 16-channel `Q2.13` fixed-point weights for evaluating the two
/// `3 -> 8` stems over a textured block in NEON `i16`.
#[derive(Debug, Clone)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) struct JointStemQ13 {
    pub(crate) w_r: [i16; 16],
    pub(crate) w_g: [i16; 16],
    pub(crate) w_b: [i16; 16],
    pub(crate) bias: [i16; 16],
}

impl JointStemQ13 {
    pub(crate) fn from_stems(
        avx8: &super::super::backbones::Stem,
        struct_v2: &super::super::backbones::Stem,
    ) -> Option<Self> {
        let mut w_r = [0i16; 16];
        let mut w_g = [0i16; 16];
        let mut w_b = [0i16; 16];
        let mut bias = [0i16; 16];
        for (base, stem) in [(0usize, avx8), (8usize, struct_v2)] {
            let ([wr, wg, wb], bi) = stem.weights();
            for c in 0..8 {
                let (r, g, b, bb) = (wr[c], wg[c], wb[c], bi[c]);
                if !r.is_finite()
                    || !g.is_finite()
                    || !b.is_finite()
                    || !bb.is_finite()
                    || bb.abs() + r.abs() + g.abs() + b.abs() > STEM_Q13_MAX_ABS_SUM
                {
                    return None;
                }
                w_r[base + c] = (r * STEM_Q13_WEIGHT_SCALE).round() as i16;
                w_g[base + c] = (g * STEM_Q13_WEIGHT_SCALE).round() as i16;
                w_b[base + c] = (b * STEM_Q13_WEIGHT_SCALE).round() as i16;
                bias[base + c] = (bb * STEM_Q13_SCALE).round() as i16;
            }
        }
        Some(Self {
            w_r,
            w_g,
            w_b,
            bias,
        })
    }
}

/// `out = relu(bias + quant_i16(input) * q)` over one row.  Returns `false`
/// when no INT16 kernel handled it.
pub(crate) fn conv_relu_i16(
    input: &[f32],
    bias: &[f32],
    repeats: u64,
    quant: &QuantI16,
    out: &mut [f32],
) -> bool {
    let c_out = bias.len();
    assert!(c_out > 0 && c_out.is_multiple_of(8));
    let c_in = quant.w.len() / c_out;
    assert!(c_in > 0);
    assert_eq!(quant.w_scale.len(), c_out);
    assert_eq!(out.len() % c_out, 0);
    let count = out.len() / c_out;
    assert_eq!(input.len(), count * c_in);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of aarch64 and slice lengths were checked above.
        return unsafe {
            match (c_in, c_out) {
                (10, 24) => {
                    super::neon::conv_relu_i16::<10, 3, 3>(input, bias, repeats, quant, out)
                }
                (29, 16) => {
                    super::neon::conv_relu_i16::<29, 2, 4>(input, bias, repeats, quant, out)
                }
                _ => false,
            }
        };
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = repeats;
    #[allow(unreachable_code)]
    false
}

/// `out = relu(bias + q * packed_weights)` over one row, where `q` already
/// holds fixed-point `i16` activations and the weights were pre-scaled to
/// match their per-input divisors.  No per-row activation scan or
/// quantization is needed.
pub(crate) fn conv_relu_i16_prequant(
    q_in: &[i16],
    bias: &[f32],
    repeats: u64,
    quant: &QuantI16,
    out: &mut [f32],
) -> bool {
    let c_out = bias.len();
    assert!(c_out > 0 && c_out.is_multiple_of(8));
    let c_in = quant.w.len() / c_out;
    assert!(c_in > 0);
    assert_eq!(quant.w_scale.len(), c_out);
    assert_eq!(out.len() % c_out, 0);
    let count = out.len() / c_out;
    assert_eq!(q_in.len(), count * c_in);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of aarch64 and slice lengths were checked above.
        return unsafe {
            match (c_in, c_out) {
                (10, 24) => {
                    super::neon::conv_relu_i16_prequant::<10, 3, 3>(q_in, bias, repeats, quant, out)
                }
                (29, 16) => {
                    super::neon::conv_relu_i16_prequant::<29, 2, 4>(q_in, bias, repeats, quant, out)
                }
                _ => return false,
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        use super::avx2::{conv_relu_i16_prequant as avx2, conv_relu_i16_prequant_vnni as vnni};
        // SAFETY: the features were detected and slice lengths were checked above.
        unsafe {
            match (c_in, c_out, has_avx512_vnni()) {
                (10, 24, true) => vnni::<10, 3, 4>(q_in, bias, repeats, quant, out),
                (10, 24, false) => avx2::<10, 3, 4>(q_in, bias, repeats, quant, out),
                (29, 16, true) => vnni::<29, 2, 4>(q_in, bias, repeats, quant, out),
                (29, 16, false) => avx2::<29, 2, 4>(q_in, bias, repeats, quant, out),
                _ => return false,
            }
        }
        return true;
    }
    #[allow(unreachable_code)]
    false
}

/// `out = relu(bias + quant(input) * q)` over one row, for rectangular
/// pointwise projections.  Returns `false` when no INT8 kernel handled it.
pub(crate) fn conv_relu_i8(
    input: &[f32],
    bias: &[f32],
    repeats: u64,
    quant: &QuantI8,
    out: &mut [f32],
) -> bool {
    let c_out = bias.len();
    let c_in = quant.w_packed.len() / c_out;
    assert!(c_out > 0 && c_out.is_multiple_of(8) && c_in.is_multiple_of(8));
    assert_eq!(out.len() % c_out, 0);
    let count = out.len() / c_out;
    assert_eq!(input.len(), count * c_in);
    let refs = QuantRefs {
        w_packed: &quant.w_packed,
        w_scale: &quant.w_scale,
        w_col_sum_scaled: &quant.w_col_sum_scaled,
    };
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: dotprod was detected and slice lengths were checked above.
        return unsafe {
            match (c_in, c_out) {
                (16, 24) => super::neon::conv_relu_i8::<4, 6, 4>(input, bias, repeats, refs, out),
                (24, 32) => super::neon::conv_relu_i8::<6, 8, 2>(input, bias, repeats, refs, out),
                (32, 48) => super::neon::conv_relu_i8::<8, 12, 2>(input, bias, repeats, refs, out),
                _ => return false,
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        let none = super::NO_RESIDUAL;
        // SAFETY: the features were detected and slice lengths were checked above.
        return unsafe {
            match (c_in, c_out) {
                (16, 24) => conv_u8i8!(4, 3, 4, false)(input, bias, none, repeats, refs, None, out),
                (24, 32) => conv_u8i8!(6, 4, 3, false)(input, bias, none, repeats, refs, None, out),
                (32, 48) => conv_u8i8!(8, 6, 2, false)(input, bias, none, repeats, refs, None, out),
                _ => false,
            }
        };
    }
    let _ = refs;
    false
}

#[derive(Clone, Copy)]
pub(crate) struct QuantRefs<'a> {
    pub w_packed: &'a [i8],
    pub w_scale: &'a [f32],
    pub w_col_sum_scaled: &'a [f32],
}
