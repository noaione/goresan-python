//! Per-channel INT8 weight packing for the residual pointwise convolutions.

/// Maximum `|(-x_min) * inv_scale|` accepted by single-FMA quantization.
pub(crate) const QUANT_OFF_SAFE_MAX: f32 = 1_048_576.0;
/// Most elements in one row of at most 64 blocks of 48 channels.
pub(crate) const Q_STACK_CAP: usize = 64 * 48;

/// Symmetric per-output-channel `i8` weights pre-packed for `dotprod` /
/// AVX-VNNI 1x1 convolutions.  Entries of `weight` are `(c_in, c_out)`.
#[derive(Debug, Clone)]
pub(crate) struct QuantI8 {
    pub(crate) w_packed: Box<[i8]>,
    #[cfg(target_arch = "x86_64")]
    pub(crate) w_i16: Box<[i16]>,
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
        #[cfg(target_arch = "aarch64")]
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
        #[cfg(not(target_arch = "aarch64"))]
        let _ = &mut packed;
        #[cfg(target_arch = "x86_64")]
        let mut packed_i16 = vec![0i16; len];
        #[cfg(target_arch = "x86_64")]
        {
            let n_pairs = c_in / 2;
            let n_j8 = c_out / 8;
            for kp in 0..n_pairs {
                for j in 0..n_j8 {
                    let base = (kp * n_j8 + j) * 16;
                    for lane in 0..8 {
                        let co = j * 8 + lane;
                        packed_i16[base + lane * 2] = i16::from(q[(2 * kp) * c_out + co]);
                        packed_i16[base + lane * 2 + 1] = i16::from(q[(2 * kp + 1) * c_out + co]);
                    }
                }
            }
        }
        Self {
            w_packed: packed.into_boxed_slice(),
            #[cfg(target_arch = "x86_64")]
            w_i16: packed_i16.into_boxed_slice(),
            w_scale: scale.into_boxed_slice(),
            w_col_sum_scaled: col_sum_scaled.into_boxed_slice(),
        }
    }
}

/// `out = skip + scale * relu(bias + quant(input) * pw_q)` over one row,
/// with optional already-known row min/max (fused into depthwise). Returns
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
    #[cfg(target_arch = "x86_64")]
    assert_eq!(quant.w_i16.len(), channels * channels);
    assert_eq!(quant.w_scale.len(), channels);
    assert_eq!(quant.w_col_sum_scaled.len(), channels);
    let refs = QuantRefs {
        w_packed: &quant.w_packed,
        #[cfg(target_arch = "x86_64")]
        w_x86: &quant.w_i16,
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
    if matches!(channels, 16 | 24 | 32 | 48)
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2+FMA were detected and slice lengths were checked above.
        return unsafe {
            match channels {
                16 => super::avx2::conv_relu_residual_i8::<2>(
                    input, bias, skip, scale, refs, bounds, out,
                ),
                24 => super::avx2::conv_relu_residual_i8::<3>(
                    input, bias, skip, scale, refs, bounds, out,
                ),
                32 => super::avx2::conv_relu_residual_i8::<4>(
                    input, bias, skip, scale, refs, bounds, out,
                ),
                48 => super::avx2::conv_relu_residual_i8::<6>(
                    input, bias, skip, scale, refs, bounds, out,
                ),
                _ => unreachable!(),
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
        #[cfg(target_arch = "x86_64")]
        w_x86: &quant.w_i16,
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
    let _ = refs;
    false
}

#[derive(Clone, Copy)]
pub(crate) struct QuantRefs<'a> {
    pub w_packed: &'a [i8],
    #[cfg(target_arch = "x86_64")]
    pub w_x86: &'a [i16],
    pub w_scale: &'a [f32],
    pub w_col_sum_scaled: &'a [f32],
}
