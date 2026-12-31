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
fn conv_relu_residual_i8_tracks_float32() {
    let mut rng = Stream(0x3141_5926_5358_9793);
    for channels in [16usize, 24, 32, 48] {
        for pixels in [1usize, 2, 3, 4, 5, 7, 8, 13] {
            let x = rng.vec(pixels * channels);
            let w: Vec<f32> = rng
                .vec(channels * channels)
                .into_iter()
                .map(|v| v / 3.0)
                .collect();
            let b = rng
                .vec(channels)
                .into_iter()
                .map(|v| v / 3.0)
                .collect::<Vec<_>>();
            let skip = rng.vec(pixels * channels);
            let scale = rng
                .vec(channels)
                .into_iter()
                .map(|v| v / 3.0)
                .collect::<Vec<_>>();
            // A few repeated columns, the last among them, so the
            // sparse-column path is exercised.
            let repeats = if pixels >= 7 {
                0b11_0100 | !0u64 << (pixels - 1)
            } else {
                0
            };
            let quant = QuantI8::from_weight_io(&w, channels, channels);
            let mut want = vec![0.0; pixels * channels];
            let mut got = vec![f32::NAN; pixels * channels];
            conv_relu_residual_scalar(&x, &w, &b, &skip, &scale, repeats, &mut want);
            if !conv_relu_residual_i8_with_bounds(
                &x, &b, &skip, &scale, repeats, &quant, None, &mut got,
            ) {
                continue;
            }
            let x_min = x.iter().copied().fold(f32::INFINITY, f32::min);
            let x_max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut bounded = vec![f32::NAN; pixels * channels];
            assert!(conv_relu_residual_i8_with_bounds(
                &x,
                &b,
                &skip,
                &scale,
                repeats,
                &quant,
                Some((x_min, x_max)),
                &mut bounded,
            ));
            for (i, (&a, &c)) in got.iter().zip(&bounded).enumerate() {
                assert_eq!(a.to_bits(), c.to_bits(), "bounded mismatch at {i}");
            }
            for p in 0..pixels {
                if p > 0 && repeats >> p & 1 == 1 {
                    got.copy_within((p - 1) * channels..p * channels, p * channels);
                    want.copy_within((p - 1) * channels..p * channels, p * channels);
                }
            }
            for i in 0..want.len() {
                let tolerance = 0.2 * want[i].abs().max(1.0);
                assert!(
                    (got[i] - want[i]).abs() <= tolerance,
                    "channels={channels} pixels={pixels} idx={i}: got {} want {}",
                    got[i],
                    want[i]
                );
            }
        }
    }
}

#[test]
fn conv_relu_residual_i8_matches_i8_reference() {
    let mut rng = Stream(0x2718_2818_2845_9045);
    for channels in [16usize, 24, 32, 48] {
        for pixels in [1usize, 2, 3, 4, 5, 7, 8, 13, 16] {
            let x = rng.vec(pixels * channels);
            let w = rng.vec(channels * channels);
            let b = rng.vec(channels);
            let skip = rng.vec(pixels * channels);
            let scale = rng.vec(channels);
            let quant = QuantI8::from_weight_io(&w, channels, channels);
            let mut got = vec![0.0; pixels * channels];
            if !conv_relu_residual_i8_with_bounds(&x, &b, &skip, &scale, 0, &quant, None, &mut got)
            {
                continue;
            }
            let x_min = x.iter().copied().fold(f32::INFINITY, f32::min);
            let x_max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let range = x_max - x_min;
            let x_scale = range / 255.0;
            let inv = 255.0 / range;
            let off = (-f64::from(x_min) * f64::from(inv)) as f32;
            let q: Vec<i32> = x
                .iter()
                .map(|&v| (v.mul_add(inv, off).round_ties_even() as i32 - 128).clamp(-128, 127))
                .collect();
            for p in 0..pixels {
                for co in 0..channels {
                    let mut acc = 0i32;
                    for k in 0..channels {
                        let wq = quant.w_packed
                            [((k / 4 * (channels / 4) + co / 4) * 4 + co % 4) * 4 + k % 4]
                            as i32;
                        acc += q[p * channels + k] * wq;
                    }
                    let pre = b[co]
                        + (x_min + 128.0 * x_scale) * quant.w_col_sum_scaled[co]
                        + acc as f32 * (x_scale * quant.w_scale[co]);
                    let want = skip[p * channels + co] + scale[co] * pre.max(0.0);
                    assert!(
                        (want - got[p * channels + co]).abs() < 1e-3,
                        "c={channels} px={pixels} p={p} co={co} got={} want={want}",
                        got[p * channels + co]
                    );
                }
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
            let w: Vec<f32> = rng
                .vec(channels * channels)
                .into_iter()
                .map(|v| v / 3.0)
                .collect();
            let b = rng
                .vec(channels)
                .into_iter()
                .map(|v| v / 3.0)
                .collect::<Vec<_>>();
            let skip = rng.vec(pixels * channels);
            let scale = rng
                .vec(channels)
                .into_iter()
                .map(|v| v / 3.0)
                .collect::<Vec<_>>();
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
fn depthwise_range_covers_every_computed_column() {
    const SIDE: usize = 19;
    let mut rng = Stream(0x5a5a_1234_8765_a5a5);
    for channels in [16usize, 24, 32, 48] {
        let x = rng.vec(3 * SIDE * channels);
        let rows = [0, 1, 2].map(|y| &x[y * SIDE * channels..][..SIDE * channels]);
        let w = rng.vec(9 * channels);
        let zeros = vec![0.0; channels];
        for repeats in [0u64, 0b110_0100] {
            let mut want = vec![0.0; SIDE * channels];
            depthwise_reflect_3rows_scalar(rows, SIDE, &w, &zeros, 0, &mut want);
            let mut got = vec![f32::NAN; SIDE * channels];
            let range = depthwise_reflect_3rows_no_bias_range(rows, SIDE, &w, repeats, &mut got);
            let mut seen = (f32::INFINITY, f32::NEG_INFINITY);
            for i in (0..got.len()).filter(|i| repeats >> (i / channels) & 1 == 0) {
                assert_match(got[i], want[i], &format!("c={channels} idx={i}"));
                seen = (seen.0.min(got[i]), seen.1.max(got[i]));
            }
            if let Some(range) = range {
                assert_eq!(range, seen, "c={channels} repeats={repeats:b}");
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
            stem_row(&frame, width, channels, 0, 0, &stem_a, &stem_b, None, out);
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
        stem_row(&frame, width, channels, 0, 0, &stem_a, &stem_b, None, out);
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

#[test]
fn stem_ints_row_matches_full_facts() {
    let mut rng = Stream(0x9988_7766_5544_3322);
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
    for channels in [3usize, 4] {
        let width = 32usize;
        let mut frame = vec![0u8; width * 8 * channels];
        for (i, px) in frame.chunks_exact_mut(channels).enumerate() {
            let x = (i % width) as u8;
            let y = (i / width) as u8;
            if x < 8 {
                px[..3].copy_from_slice(&[190, 80, 100]);
            } else if x < 16 {
                let v = 40 + (x + y) * 3;
                px[..3].copy_from_slice(&[v, v, v]);
            } else {
                px[..3].copy_from_slice(&[
                    x.wrapping_mul(17) ^ y,
                    x.wrapping_mul(3).wrapping_add(y.wrapping_mul(5)),
                    255u8.wrapping_sub(x.wrapping_mul(7)),
                ]);
            }
            if channels == 4 {
                px[3] = (i % 251) as u8;
            }
        }
        let count = 8;
        let mut facts = vec![Facts::default(); count];
        super::stem_ints_row(&frame, width, channels, 0, 0, &mut facts);
        for (i, facts) in facts.into_iter().enumerate() {
            let want = stem_block_scalar(&frame, width, channels, i * 4, 0, &stem_a, &stem_b);
            assert_eq!(facts, want.facts, "channels={channels} block={i}");
        }
    }
}

#[test]
fn conv_relu_i8_matches_i8_reference() {
    let mut rng = Stream(0x1618_0339_8874_9895);
    for (c_in, c_out) in [(16usize, 24usize), (24, 32), (32, 48)] {
        for pixels in [1usize, 2, 3, 4, 5, 7, 8, 13, 24] {
            let x = rng.vec(pixels * c_in);
            let w = rng.vec(c_in * c_out);
            let b = rng.vec(c_out);
            let quant = QuantI8::from_weight_io(&w, c_in, c_out);
            let mut got = vec![0.0; pixels * c_out];
            let repeats = if pixels >= 7 {
                (1u64 << 2) | (1u64 << 4)
            } else {
                0
            };
            if !conv_relu_i8(&x, &b, repeats, &quant, &mut got) {
                continue;
            }
            let x_min = x.iter().copied().fold(f32::INFINITY, f32::min);
            let x_max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let range = x_max - x_min;
            let x_scale = range / 255.0;
            let inv = 255.0 / range;
            let off = (-f64::from(x_min) * f64::from(inv)) as f32;
            let q: Vec<i32> = x
                .iter()
                .map(|&v| (v.mul_add(inv, off).round_ties_even() as i32 - 128).clamp(-128, 127))
                .collect();
            for p in 0..pixels {
                if p > 0 && repeats >> p & 1 == 1 {
                    got.copy_within((p - 1) * c_out..p * c_out, p * c_out);
                    continue;
                }
                for co in 0..c_out {
                    let mut acc = 0i32;
                    for k in 0..c_in {
                        let wq = quant.w_packed
                            [((k / 4 * (c_out / 4) + co / 4) * 4 + co % 4) * 4 + k % 4]
                            as i32;
                        acc += q[p * c_in + k] * wq;
                    }
                    let pre = b[co]
                        + (x_min + 128.0 * x_scale) * quant.w_col_sum_scaled[co]
                        + acc as f32 * (x_scale * quant.w_scale[co]);
                    let want = pre.max(0.0);
                    assert!(
                        (want - got[p * c_out + co]).abs() < 1e-3,
                        "c_in={c_in} c_out={c_out} px={pixels} p={p} co={co} got={} want={want}",
                        got[p * c_out + co]
                    );
                }
            }
        }
    }
}

#[test]
fn conv_relu_i16_tracks_float32() {
    let mut rng = Stream(0x5151_2345_6789_abcd);
    for (inputs, outputs) in [(10usize, 24usize), (29, 16)] {
        for pixels in [1usize, 2, 3, 5, 8, 13] {
            let x: Vec<f32> = rng
                .vec(pixels * inputs)
                .into_iter()
                .map(|v| v / 3.0)
                .collect();
            let w: Vec<f32> = rng
                .vec(inputs * outputs)
                .into_iter()
                .map(|v| v / 3.0)
                .collect();
            let b: Vec<f32> = rng.vec(outputs).into_iter().map(|v| v / 3.0).collect();
            let quant = QuantI16::from_weight_io(&w, inputs, outputs);
            let mut want = vec![0.0f32; pixels * outputs];
            conv_relu_scalar(&x, &w, outputs, inputs, &b, 0, &mut want);
            let mut got = vec![0.0f32; pixels * outputs];
            if !conv_relu_i16(&x, &b, 0, &quant, &mut got) {
                continue;
            }
            for i in 0..want.len() {
                let tolerance = 0.02 * want[i].abs().max(1.0);
                assert!(
                    (got[i] - want[i]).abs() <= tolerance,
                    "inputs={inputs} outputs={outputs} px={pixels} idx={i}: got {} want {}",
                    got[i],
                    want[i]
                );
            }
        }
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn q13_stem_matches_float_stem() {
    let mut rng = Stream(0x0123_4567_89ab_cdef);
    let mut make_stem = || {
        let mut bytes = Vec::new();
        for _ in 0..32 {
            let value = rng.next() / 3.0;
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Stem::read(&mut crate::weights::Reader::new("s", &bytes)).expect("stem")
    };
    let avx8 = make_stem();
    let struct_v2 = make_stem();
    let q13 = JointStemQ13::from_stems(&avx8, &struct_v2).expect("small weights fit q13");
    let width = 64usize;
    let height = 16usize;
    let frame: Vec<u8> = (0..width * height * 3)
        .map(|i| {
            let x = (i / 3) % width;
            let y = (i / 3) / width;
            ((x * 13 + y * 7 + (x * y) % 97) & 0xff) as u8
        })
        .collect();
    let mut without = super::super::backbones::Blocks::default();
    let mut with = super::super::backbones::Blocks::default();
    let count = width / 4;
    without.resize(count);
    with.resize(count);
    stem_row(
        &frame,
        width,
        3,
        0,
        0,
        &avx8,
        &struct_v2,
        None,
        without.row_mut(0..count),
    );
    stem_row(
        &frame,
        width,
        3,
        0,
        0,
        &avx8,
        &struct_v2,
        Some(&q13),
        with.row_mut(0..count),
    );
    for i in 0..count {
        let (a, b) = (without.block(i), with.block(i));
        assert_eq!(a.facts, b.facts, "block {i} facts");
        for k in 0..16 {
            assert!(
                (a.avx8[k] - b.avx8[k]).abs() <= 2e-3,
                "block {i} avx8[{k}]: {} vs {}",
                a.avx8[k],
                b.avx8[k]
            );
        }
        for k in 0..8 {
            assert!(
                (a.avx8_mean[k] - b.avx8_mean[k]).abs() <= 2e-3,
                "block {i} avx8_mean[{k}]: {} vs {}",
                a.avx8_mean[k],
                b.avx8_mean[k]
            );
            assert!(
                (a.struct_max[k] - b.struct_max[k]).abs() <= 2e-3,
                "block {i} struct_max[{k}]: {} vs {}",
                a.struct_max[k],
                b.struct_max[k]
            );
        }
    }
}

#[test]
fn top_mean_and_pool_row_match_scalar_bit_for_bit() {
    use super::super::backbones::top_mean_scalar;
    let mut rng = Stream(0x2468_1357_ace0_9bdf);
    for channels in [16usize, 24, 32, 48] {
        for pixels in [1usize, 3, 16, 64] {
            let data = rng.vec(pixels * channels);
            for k in [4usize, 8] {
                let mut got = vec![0.0f32; channels];
                if !top_mean(&data, channels, k, &mut got) {
                    continue;
                }
                let want: Vec<f32> = match (channels, k) {
                    (16, 4) => top_mean_scalar::<16, 4>(&data).to_vec(),
                    (16, 8) => top_mean_scalar::<16, 8>(&data).to_vec(),
                    (24, 4) => top_mean_scalar::<24, 4>(&data).to_vec(),
                    (24, 8) => top_mean_scalar::<24, 8>(&data).to_vec(),
                    (32, 4) => top_mean_scalar::<32, 4>(&data).to_vec(),
                    (32, 8) => top_mean_scalar::<32, 8>(&data).to_vec(),
                    (48, 4) => top_mean_scalar::<48, 4>(&data).to_vec(),
                    (48, 8) => top_mean_scalar::<48, 8>(&data).to_vec(),
                    _ => unreachable!(),
                };
                for i in 0..channels {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "top_mean c={channels} px={pixels} k={k} i={i}"
                    );
                }
            }
            for size in [2usize, 4] {
                let out_pixels = pixels / size;
                if out_pixels == 0 {
                    continue;
                }
                let row = rng.vec(out_pixels * size * channels);
                let init = rng.vec(out_pixels * channels);
                let mut want = init.clone();
                for (out_px, chunk) in want
                    .chunks_exact_mut(channels)
                    .zip(row.chunks_exact(size * channels))
                {
                    for px in chunk.chunks_exact(channels) {
                        for (o, &v) in out_px.iter_mut().zip(px) {
                            *o += v;
                        }
                    }
                }
                let mut got = init;
                if !pool_row(&row, size, channels, &mut got) {
                    continue;
                }
                for i in 0..got.len() {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "pool_row c={channels} size={size} px={pixels} i={i}"
                    );
                }
            }
        }
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn integer_row_sums_and_high_pass_match_scalar() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let plane: [i16; 64] = std::array::from_fn(|_| (next() % 8161) as i16 - 4080);
    let (sum, squares) = super::sum_squares_i16(&plane);
    let want_sum: i32 = plane.iter().map(|&v| i32::from(v)).sum();
    let want_squares: i32 = plane.iter().map(|&v| i32::from(v) * i32::from(v)).sum();
    assert_eq!((sum, squares), (want_sum, want_squares));

    let row: [i32; 198] = std::array::from_fn(|_| next() as i32 % 16_000 - 8_000);
    let above: [i32; 198] = std::array::from_fn(|_| next() as i32 % 16_000 - 8_000);
    let below: [i32; 198] = std::array::from_fn(|_| next() as i32 % 16_000 - 8_000);
    for inside in [6i32, 9] {
        let mut got = [0i32; 192];
        super::high_pass_row(&above, &row, &below, inside, &mut got);
        let column: [i32; 198] = std::array::from_fn(|i| above[i] + row[i] + below[i]);
        let rows = inside / 3;
        let distance = |i: usize, count: i32| {
            let sum = column[i] + column[i + 3] + column[i + 6];
            (count * row[i + 3] - sum).abs() * (36 / count)
        };
        for (i, &value) in got.iter().enumerate() {
            let count = if matches!(i, 0 | 1 | 2 | 189 | 190 | 191) {
                rows * 2
            } else {
                inside
            };
            assert_eq!(value, distance(i, count), "inside={inside} lane {i}");
        }
    }
}

/// `vpmaddubsw` saturates where `vpdpbusd` does not, unless the weights are
/// packed for it.  Dispatch only ever runs one of them, so call both.
#[test]
#[cfg(target_arch = "x86_64")]
fn u8i8_kernels_agree_and_never_saturate() {
    use super::avx2::{conv_relu_u8i8, conv_relu_u8i8_vnni};
    const PIXELS: usize = 7;
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return;
    }
    let vnni = is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl");
    let mut rng = Stream(0x0bad_cafe_dead_beef);
    let random = rng.vec(24 * 32);
    // Pairs of equal weights use the whole bound: 64 + 64 = 128.
    for (label, w) in [
        ("random", random),
        ("ones", vec![1.0; 24 * 32]),
        ("minus ones", vec![-1.0; 24 * 32]),
    ] {
        // Mostly the largest quantized input, 255.
        let x: Vec<f32> = (0..PIXELS * 24)
            .map(|i| if i % 11 == 0 { 0.0 } else { 1.0 })
            .collect();
        // Large enough that no output is cut off at zero.
        let b = vec![100.0; 32];
        let quant = QuantI8::from_weight_io(&w, 24, 32);
        let refs = QuantRefs {
            w_packed: &quant.w_packed,
            w_scale: &quant.w_scale,
            w_col_sum_scaled: &quant.w_col_sum_scaled,
        };
        let mut want = vec![0.0; PIXELS * 32];
        conv_relu_scalar(&x, &w, 32, 24, &b, 0, &mut want);
        let mut got = vec![0.0; PIXELS * 32];
        // SAFETY: the features were detected and every length fits the shape.
        assert!(unsafe {
            conv_relu_u8i8::<6, 4, 3, false>(&x, &b, NO_RESIDUAL, 0, refs, None, &mut got)
        });
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert!(
                (got - want).abs() < 0.3,
                "{label} {i}: got {got} want {want}"
            );
        }
        if vnni {
            let mut other = vec![0.0; PIXELS * 32];
            // SAFETY: as above, with AVX-512 VNNI and VL.
            assert!(unsafe {
                conv_relu_u8i8_vnni::<6, 4, 3, false>(
                    &x,
                    &b,
                    NO_RESIDUAL,
                    0,
                    refs,
                    None,
                    &mut other,
                )
            });
            assert_eq!(got, other, "{label}");
        }
    }
}

#[test]
fn conv_relu_i16_prequant_matches_integer_reference() {
    let mut rng = Stream(0x7777_1111_3333_9999);
    for (inputs, outputs) in [(10usize, 24usize), (29, 16)] {
        for pixels in [1usize, 3, 4, 9] {
            let q: Vec<i16> = rng
                .vec(pixels * inputs)
                .into_iter()
                .map(|v| (v * 2000.0) as i16)
                .collect();
            let w: Vec<f32> = rng.vec(inputs * outputs);
            let b = rng.vec(outputs);
            let quant = QuantI16::from_weight_io(&w, inputs, outputs);
            let mut got = vec![0.0; pixels * outputs];
            if !conv_relu_i16_prequant(&q, &b, 0, &quant, &mut got) {
                continue;
            }
            for (i, &got) in got.iter().enumerate() {
                let (p, co) = (i / outputs, i % outputs);
                let sum: i32 = (0..inputs)
                    .map(|k| i32::from(q[p * inputs + k]) * i32::from(quant.w[k * outputs + co]))
                    .sum();
                let want = (sum as f32).mul_add(quant.w_scale[co], b[co]).max(0.0);
                assert_eq!(got, want, "{inputs}->{outputs} px={pixels} idx={i}");
            }
        }
    }
}

/// Blocks whose `small` values reach their limits, with runs of equal ones and
/// pairs that differ in one field only.
fn random_facts(rng: &mut Stream) -> [Facts; 64] {
    let mut facts = [Facts::default(); 64];
    for x in 0..64 {
        let mut value = |limit: f32| (rng.next() / 3.0 * limit).round() as i16;
        facts[x] = Facts {
            small: [
                std::array::from_fn(|_| value(4080.0).abs()),
                std::array::from_fn(|_| value(255.0)),
                std::array::from_fn(|_| value(255.0)),
                std::array::from_fn(|_| value(510.0).abs()),
            ],
            solid: None,
            green_range: (x % 3) as u8,
        };
        match x {
            5 | 6 | 40 | 63 => facts[x] = facts[x - 1],
            20 => {
                facts[x] = facts[x - 1];
                facts[x].green_range += 1;
            }
            21..33 => {
                facts[x] = facts[x - 1];
                facts[x].small.as_flattened_mut()[x - 21] ^= 1;
            }
            _ => {}
        }
    }
    facts[50].small = [[4080, 0, 4080], [255; 3], [-255; 3], [510; 3]];
    facts
}

#[test]
fn tile_statistics_match_scalar() {
    let mut rng = Stream(0x5bd1_e995_9e37_79b9);
    for _ in 0..50 {
        let facts = random_facts(&mut rng);
        let got = super::moments_row(&facts);
        assert_eq!(got, super::moments_row_portable(&facts));
        let repeats = [5, 6, 40, 63].iter().fold(0u64, |bits, x| bits | 1 << x);
        assert_eq!(got.repeats, repeats);
    }
    // The largest sums there can be.
    let mut facts = [Facts::solid([255, 0, 255]); 64];
    for facts in &mut facts {
        facts.small[1] = [255; 3];
        facts.small[2] = [-255; 3];
    }
    assert_eq!(
        super::moments_row(&facts),
        super::moments_row_portable(&facts)
    );
}

#[test]
fn struct_inputs_match_scalar_bit_for_bit() {
    let mut rng = Stream(0x1656_67b1_9e37_79f9);
    for round in 0..50 {
        let facts = random_facts(&mut rng);
        let struct_max: Vec<[f32; 8]> = (0..64)
            .map(|_| std::array::from_fn(|_| rng.next()))
            .collect();
        let d: Vec<i32> = (0..192)
            .map(|_| (rng.next() / 3.0 * 4080.0) as i32)
            .collect();
        let high_pass: Vec<i32> = d.iter().map(|d| d.abs() * 36).collect();
        let inv_deviation = std::array::from_fn(|_| rng.next().abs() * 40.0);
        let repeats = if round % 2 == 0 {
            0
        } else {
            0b110_0000 | 1 << 63
        };
        // What no block writes has to stay.
        let (mut got, mut want) = (vec![77.0; 64 * 29], vec![77.0; 64 * 29]);
        let (f, s, d, h) = (&facts, &struct_max, &d, &high_pass);
        super::struct_inputs_row(f, s, d, h, inv_deviation, repeats, &mut got);
        super::struct_inputs_row_scalar(f, s, d, h, inv_deviation, repeats, &mut want);
        assert_eq!(got, want, "round {round}");
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn exp_kernels_match_scalar() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    let mut rng = Stream(0x5851_f42d_4c95_7f2d);
    // Every size the silu sees, from beyond the clamp to around zero.
    let mut got: Vec<f32> = [0.01, 1.0, 10.0, 60.0]
        .iter()
        .flat_map(|scale| rng.vec(2048).into_iter().map(move |v| v * scale))
        .collect();
    let want: Vec<f32> = got.iter().map(|v| v / (1.0 + (-v).exp())).collect();
    silu_in_place(&mut got);
    for (got, want) in got.iter().zip(&want) {
        let tolerance = want.abs() * 4e-7 + 1e-30;
        assert!((got - want).abs() <= tolerance, "{got} is not {want}");
    }

    // The lengths of the turbo part and of a whole vector.
    for len in [65, VECTOR] {
        let (row, alpha) = (rng.vec(len), rng.vec(len));
        let extreme: Vec<f32> = alpha.iter().map(|a| 3.0f32.copysign(*a)).collect();
        let mut got = vec![0.5; len];
        add_exp_row(&row, &alpha, &extreme, &mut got);
        for i in 0..len {
            let want = 0.5 + (alpha[i] * (row[i] - extreme[i])).exp();
            assert!(
                (got[i] - want).abs() <= 4e-7,
                "{len} {i}: {} {want}",
                got[i]
            );
        }
    }
}
