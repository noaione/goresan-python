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
        Self {
            w_packed: packed.into_boxed_slice(),
            w_scale: scale.into_boxed_slice(),
            w_col_sum_scaled: col_sum_scaled.into_boxed_slice(),
        }
    }
}

/// `out = skip + scale * relu(bias + quant(input) * pw_q)` over one row.
/// Returns `false` when no INT8 kernel handled the row and the caller should
/// run the exact float32 kernel instead.
pub(crate) fn conv_relu_residual_i8(
    input: &[f32],
    bias: &[f32],
    skip: &[f32],
    scale: &[f32],
    repeats: u64,
    quant: &QuantI8,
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
                    input, bias, skip, scale, repeats, refs, out,
                ),
                24 => super::neon::conv_relu_residual_i8::<6, 4>(
                    input, bias, skip, scale, repeats, refs, out,
                ),
                32 => super::neon::conv_relu_residual_i8::<8, 2>(
                    input, bias, skip, scale, repeats, refs, out,
                ),
                48 => super::neon::conv_relu_residual_i8::<12, 2>(
                    input, bias, skip, scale, repeats, refs, out,
                ),
                _ => unreachable!(),
            }
        };
    }
    let _ = refs;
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
                (24, 32) => super::neon::conv_relu_i8::<6, 8, 3>(input, bias, repeats, refs, out),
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
    pub w_scale: &'a [f32],
    pub w_col_sum_scaled: &'a [f32],
}
