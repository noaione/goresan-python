//! SIMD kernels for OGSOX v2 convolutions.
//!
//! Every kernel keeps exact ascending reduction order without fused
//! multiply-add so outputs match the scalar loops bit for bit.

use crate::math::{dense_transposed, relu_in_place};

use super::gray::is_low_chroma_scalar;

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

    use super::is_low_chroma_scalar;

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
                            row[g] = vaddq_f32(row[g], vmulq_laneq_f32::<0>(w0, x));
                        }
                    }
                    let wp = w_base.add((c + 1) * outputs);
                    for g in 0..OUT_VECS {
                        let w1 = vld1q_f32(wp.add(g * 4));
                        for (row, &x) in acc.iter_mut().zip(&xv) {
                            row[g] = vaddq_f32(row[g], vmulq_laneq_f32::<1>(w1, x));
                        }
                    }
                    let wp = w_base.add((c + 2) * outputs);
                    for g in 0..OUT_VECS {
                        let w2 = vld1q_f32(wp.add(g * 4));
                        for (row, &x) in acc.iter_mut().zip(&xv) {
                            row[g] = vaddq_f32(row[g], vmulq_laneq_f32::<2>(w2, x));
                        }
                    }
                    let wp = w_base.add((c + 3) * outputs);
                    for g in 0..OUT_VECS {
                        let w3 = vld1q_f32(wp.add(g * 4));
                        for (row, &x) in acc.iter_mut().zip(&xv) {
                            row[g] = vaddq_f32(row[g], vmulq_laneq_f32::<3>(w3, x));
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
                            row[g] = vaddq_f32(row[g], vmulq_f32(wv, x));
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
                            vaddq_f32(sk, vmulq_f32(sc, relu))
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
                        *a = vaddq_f32(*a, vmulq_f32(wv, xv));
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
                        vaddq_f32(sk, vmulq_f32(sc, relu))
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
                        *a = vaddq_f32(*a, vmulq_f32(val, wt));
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

        // Interior rows: left border, branchless interior, right border.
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

            let r0 = unsafe { in_base.add((y - 1) * row_stride) };
            let r1 = unsafe { in_base.add(y * row_stride) };
            let r2 = unsafe { in_base.add((y + 1) * row_stride) };
            for x in 1..side - 1 {
                let mut acc = bias_v;
                let left = (x - 1) * channels;
                let mid = x * channels;
                let right = (x + 1) * channels;
                let taps = [
                    (r0, left, 0usize),
                    (r0, mid, 1),
                    (r0, right, 2),
                    (r1, left, 3),
                    (r1, mid, 4),
                    (r1, right, 5),
                    (r2, left, 6),
                    (r2, mid, 7),
                    (r2, right, 8),
                ];
                for (row_ptr, col_off, k) in taps {
                    let p_ptr = unsafe { row_ptr.add(col_off) };
                    let kw_ptr = unsafe { w_base.add(k * channels) };
                    for (g, a) in acc.iter_mut().enumerate() {
                        unsafe {
                            let val = vld1q_f32(p_ptr.add(g * 4));
                            let wt = vld1q_f32(kw_ptr.add(g * 4));
                            *a = vaddq_f32(*a, vmulq_f32(val, wt));
                        }
                    }
                }
                let out_ptr = unsafe { row_out.add(mid) };
                for (g, a) in acc.into_iter().enumerate() {
                    unsafe {
                        vst1q_f32(out_ptr.add(g * 4), a);
                    }
                }
            }

            let right_out = unsafe { row_out.add((side - 1) * channels) };
            unsafe {
                depthwise_pixel(
                    in_base,
                    w_base,
                    &bias_v,
                    side,
                    [y - 1, y, y + 1],
                    reflect(side - 1),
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
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "conv_relu {inputs}->{outputs} px={pixels} idx={i}"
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
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "conv_relu_residual c={channels} px={pixels} idx={i}"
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
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "depthwise c={channels} side={side} idx={i}"
                    );
                }
            }
        }
    }
}
