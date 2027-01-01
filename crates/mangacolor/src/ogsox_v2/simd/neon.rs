use std::arch::aarch64::*;

use super::super::backbones::{
    BlockRowMut, Facts, HIGH_PASS_UNIT, INV_255, INV_4080, LUMA, SOFT_CLAMP, Stem, StemBlock,
    TILE_BLOCKS,
};
use super::super::gray::{TINT_BLOCK_LIMIT, TINT_PIXEL_MAX};
use super::{
    Columns, I16_QMAX, JointStemQ13, Q_STACK_CAP, QUANT_OFF_SAFE_MAX, QuantI16, QuantRefs,
    RowMoments, is_low_chroma_scalar,
};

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

#[inline]
#[target_feature(enable = "neon")]
unsafe fn eval_rgb_block_q13(
    row_base: *const u8,
    row_bytes: usize,
    channels: usize,
    q13: &JointStemQ13,
) -> ([float32x4_t; 2], [float32x4_t; 2], [float32x4_t; 2]) {
    let (avx_wr, avx_wg, avx_wb, avx_b) = unsafe {
        (
            vld1q_s16(q13.w_r.as_ptr()),
            vld1q_s16(q13.w_g.as_ptr()),
            vld1q_s16(q13.w_b.as_ptr()),
            vld1q_s16(q13.bias.as_ptr()),
        )
    };
    let (str_wr, str_wg, str_wb, str_b) = unsafe {
        (
            vld1q_s16(q13.w_r.as_ptr().add(8)),
            vld1q_s16(q13.w_g.as_ptr().add(8)),
            vld1q_s16(q13.w_b.as_ptr().add(8)),
            vld1q_s16(q13.bias.as_ptr().add(8)),
        )
    };
    let mut avx_max = vdupq_n_s16(0);
    let mut str_max = vdupq_n_s16(0);
    let mut avx_sum_lo = vdupq_n_u32(0);
    let mut avx_sum_hi = vdupq_n_u32(0);
    for dy in 0..4 {
        let row = unsafe { row_base.add(dy * row_bytes) };
        for dx in 0..4 {
            let px = unsafe { row.add(dx * channels) };
            let (r, g, b) = unsafe {
                (
                    i16::from(*px) << 7,
                    i16::from(*px.add(1)) << 7,
                    i16::from(*px.add(2)) << 7,
                )
            };
            let (r, g, b) = (vdupq_n_s16(r), vdupq_n_s16(g), vdupq_n_s16(b));
            let at = vaddq_s16(
                vaddq_s16(avx_b, vqrdmulhq_s16(r, avx_wr)),
                vaddq_s16(vqrdmulhq_s16(g, avx_wg), vqrdmulhq_s16(b, avx_wb)),
            );
            let aa = vabsq_s16(at);
            avx_max = vmaxq_s16(avx_max, aa);
            let au = vreinterpretq_u16_s16(aa);
            avx_sum_lo = vaddw_u16(avx_sum_lo, vget_low_u16(au));
            avx_sum_hi = vaddw_high_u16(avx_sum_hi, au);
            let st = vaddq_s16(
                vaddq_s16(str_b, vqrdmulhq_s16(r, str_wr)),
                vaddq_s16(vqrdmulhq_s16(g, str_wg), vqrdmulhq_s16(b, str_wb)),
            );
            str_max = vmaxq_s16(str_max, vabsq_s16(st));
        }
    }
    let inv_q = vdupq_n_f32(1.0 / 8192.0);
    let inv_16q = vdupq_n_f32(1.0 / (8192.0 * 16.0));
    let am = vreinterpretq_u16_s16(avx_max);
    let sm = vreinterpretq_u16_s16(str_max);
    let avx_max = [
        vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(am))), inv_q),
        vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(am)), inv_q),
    ];
    let avx_avg = [
        vmulq_f32(vcvtq_f32_u32(avx_sum_lo), inv_16q),
        vmulq_f32(vcvtq_f32_u32(avx_sum_hi), inv_16q),
    ];
    let str_max = [
        vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(sm))), inv_q),
        vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(sm)), inv_q),
    ];
    (avx_max, avx_avg, str_max)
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
    joint_q13: Option<&JointStemQ13>,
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
                let [f0, f1] = [0, 1]
                    .map(|i| veorq_s32(vreinterpretq_s32_f32(a0[i]), vreinterpretq_s32_f32(a1[i])));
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

            if let Some(q13) = joint_q13 {
                let (a_max, a_abs_mean, s_max) =
                    eval_rgb_block_q13(row_base.add(col * 4 * channels), row_bytes, channels, q13);
                let colors = [
                    vdupq_n_f32(mean[0]),
                    vdupq_n_f32(mean[1]),
                    vdupq_n_f32(mean[2]),
                ];
                let a_mean = avx8.eval::<0>(colors);
                block = finish(a_max, a_abs_mean, a_mean, s_max);
                out.set(col, &block);
                continue;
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

/// Reduce a row of 4x4 blocks into their integer [`Facts`] only, skipping the
/// floating-point stem projections that only `avx8` and `struct_v2` need.
///
/// # Safety
///
/// Caller guarantees each block in `out` is inside `pixels` with row width
/// `width`, and `channels` is 3 or 4.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn stem_ints_row(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
    out: &mut [Facts],
) {
    const X: u8 = 0xff;
    const BY_CHANNEL: [[u8; 16]; 2] = [
        [0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, X, X, X, X],
        [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, X, X, X, X],
    ];
    const FIRST: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, X, X, X, X];
    const BY_QUARTER: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

    let row_bytes = width * channels;
    unsafe {
        let row_base = pixels.as_ptr().add(y * row_bytes + x * channels);
        let by_channel = vld1q_u8(BY_CHANNEL[channels - 3].as_ptr());
        let first = vld1q_u8(FIRST.as_ptr());
        let by_quarter = vld1q_u8(BY_QUARTER.as_ptr());
        let mut block = Facts::default();
        let mut before = [vdupq_n_u8(X); 4];

        for (col, slot) in out.iter_mut().enumerate() {
            let base = row_base.add(col * 4 * channels);
            let rows: [uint8x16_t; 4] = std::array::from_fn(|dy| {
                let row = base.add(dy * row_bytes);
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
            if !differ(before) {
                *slot = block;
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
                let [r, g, b] = color.map(i16::from);
                let d = [r - g, g - b, r - b];
                block = Facts {
                    small: [[r * 16, g * 16, b * 16], d, d, d.map(|v| (v * 2).abs())],
                    solid: Some(color),
                    green_range: 0,
                };
                *slot = block;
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
            block = Facts {
                small: [sums, max_d, min_d, quarter_mid],
                solid: None,
                green_range: brightest - darkest,
            };
            *slot = block;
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
                    let bins =
                        vcombine_u8(bin(low[0], low[1], low[2]), bin(high[0], high[1], high[2]));
                    for ((sum, tint), side) in sums.iter_mut().zip(tint).zip([0, 2]) {
                        let expected = vqtbl1q_s8(tint, bins);
                        let cast =
                            |v: [uint16x8_t; 3]| vreinterpretq_s16_u16(vsubq_u16(v[side], v[1]));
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
                    // Keeps NaN, as the scalar `if value < 0.0 { 0.0 } else
                    // { value }`, and `acc` starts at 0.0, so no sum is -0.0.
                    let relu = vmaxq_f32(sum, zero);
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
pub(super) unsafe fn max_sum_row<const VECS: usize>(row: &[f32], max: &mut [f32], sum: &mut [f32]) {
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
unsafe fn depthwise_span<const N: usize, const TRACK: bool>(
    rows: [*const f32; 3],
    channels: usize,
    weight: &[float32x4_t; 9],
    bias: float32x4_t,
    out: *mut f32,
    range_min: &mut float32x4_t,
    range_max: &mut float32x4_t,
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
            if TRACK {
                *range_min = vminq_f32(*range_min, sum);
                *range_max = vmaxq_f32(*range_max, sum);
            }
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
    unsafe {
        let _ = depthwise_reflect_3rows_inner::<VECS, false>(
            rows,
            side,
            weight,
            Some(bias),
            repeats,
            out,
        );
    }
}

pub(super) unsafe fn depthwise_reflect_3rows_no_bias<const VECS: usize>(
    rows: [&[f32]; 3],
    side: usize,
    weight: &[f32],
    repeats: u64,
    out: &mut [f32],
) {
    unsafe {
        let _ =
            depthwise_reflect_3rows_inner::<VECS, false>(rows, side, weight, None, repeats, out);
    }
}

pub(super) unsafe fn depthwise_reflect_3rows_no_bias_range<const VECS: usize>(
    rows: [&[f32]; 3],
    side: usize,
    weight: &[f32],
    repeats: u64,
    out: &mut [f32],
) -> (f32, f32) {
    unsafe { depthwise_reflect_3rows_inner::<VECS, true>(rows, side, weight, None, repeats, out) }
}

unsafe fn depthwise_reflect_3rows_inner<const VECS: usize, const TRACK: bool>(
    rows: [&[f32]; 3],
    side: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    repeats: u64,
    out: &mut [f32],
) -> (f32, f32) {
    let channels = VECS * 4;
    let right = side - 1;
    let (mut range_min, mut range_max) =
        unsafe { (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::NEG_INFINITY)) };
    for at in (0..channels).step_by(4) {
        // SAFETY: the caller guarantees the lengths, and every column read
        // or written below is less than `side`.
        unsafe {
            let weight: [float32x4_t; 9] =
                std::array::from_fn(|k| vld1q_f32(weight.as_ptr().add(k * channels + at)));
            let bias = match bias {
                Some(bias) => vld1q_f32(bias.as_ptr().add(at)),
                None => vdupq_n_f32(0.0),
            };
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
                if TRACK {
                    range_min = vminq_f32(range_min, sum);
                    range_max = vmaxq_f32(range_max, sum);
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
                    8 => depthwise_span::<8, TRACK>(
                        rows,
                        channels,
                        &weight,
                        bias,
                        out,
                        &mut range_min,
                        &mut range_max,
                    ),
                    4 => depthwise_span::<4, TRACK>(
                        rows,
                        channels,
                        &weight,
                        bias,
                        out,
                        &mut range_min,
                        &mut range_max,
                    ),
                    _ => depthwise_span::<1, TRACK>(
                        rows,
                        channels,
                        &weight,
                        bias,
                        out,
                        &mut range_min,
                        &mut range_max,
                    ),
                }
                x = from + count;
            }
        }
    }
    if TRACK {
        unsafe { (vminvq_f32(range_min), vmaxvq_f32(range_max)) }
    } else {
        (0.0, 0.0)
    }
}

#[target_feature(enable = "neon")]
unsafe fn quantize_row_i8(input: &[f32], n_elems: usize, inv_scale: f32, off: f32, q_ptr: *mut i8) {
    let in_ptr = input.as_ptr();
    let vinv = vdupq_n_f32(inv_scale);
    let voff = vdupq_n_f32(off);
    let v128 = vdupq_n_s32(128);
    let mut i = 0usize;
    while i + 16 <= n_elems {
        unsafe {
            let v0 = vsubq_s32(
                vcvtnq_s32_f32(vfmaq_f32(voff, vld1q_f32(in_ptr.add(i)), vinv)),
                v128,
            );
            let v1 = vsubq_s32(
                vcvtnq_s32_f32(vfmaq_f32(voff, vld1q_f32(in_ptr.add(i + 4)), vinv)),
                v128,
            );
            let v2 = vsubq_s32(
                vcvtnq_s32_f32(vfmaq_f32(voff, vld1q_f32(in_ptr.add(i + 8)), vinv)),
                v128,
            );
            let v3 = vsubq_s32(
                vcvtnq_s32_f32(vfmaq_f32(voff, vld1q_f32(in_ptr.add(i + 12)), vinv)),
                v128,
            );
            let s01 = vcombine_s16(vqmovn_s32(v0), vqmovn_s32(v1));
            let s23 = vcombine_s16(vqmovn_s32(v2), vqmovn_s32(v3));
            vst1q_s8(q_ptr.add(i), vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        }
        i += 16;
    }
    if i + 8 <= n_elems {
        unsafe {
            let v0 = vsubq_s32(
                vcvtnq_s32_f32(vfmaq_f32(voff, vld1q_f32(in_ptr.add(i)), vinv)),
                v128,
            );
            let v1 = vsubq_s32(
                vcvtnq_s32_f32(vfmaq_f32(voff, vld1q_f32(in_ptr.add(i + 4)), vinv)),
                v128,
            );
            let s01 = vcombine_s16(vqmovn_s32(v0), vqmovn_s32(v1));
            vst1_s8(q_ptr.add(i), vqmovn_s16(s01));
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn conv1x1_neon_dotprod_block<
    const CHUNKS_IN4: usize,
    const CHUNKS_OUT4: usize,
    const PIX: usize,
    const RES_ADD: bool,
>(
    q_in: &[i8],
    skip: &[f32],
    at: [usize; PIX],
    w_packed: &[i8],
    eff_scale: &[f32],
    eff_bias: &[f32],
    scale: &[f32],
    out: &mut [f32],
) {
    let c_in = CHUNKS_IN4 * 4;
    let c_out = CHUNKS_OUT4 * 4;
    let q_base = q_in.as_ptr();
    let mut w_ptr = w_packed.as_ptr();
    let skip_ptr = skip.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut acc = [[vdupq_n_s32(0); CHUNKS_OUT4]; PIX];
    for k4 in 0..CHUNKS_IN4 {
        let mut a_vec = [vdupq_n_s8(0); PIX];
        for (q, av) in a_vec.iter_mut().enumerate() {
            let a4 = unsafe {
                std::ptr::read_unaligned(q_base.add(at[q] * c_in + k4 * 4).cast::<i32>())
            };
            *av = vreinterpretq_s8_s32(vdupq_n_s32(a4));
        }
        for j in 0..CHUNKS_OUT4 {
            let wj = unsafe { vld1q_s8(w_ptr.add(j * 16)) };
            for (acc_q, &aq) in acc.iter_mut().zip(&a_vec) {
                acc_q[j] = vdotq_s32(acc_q[j], aq, wj);
            }
        }
        w_ptr = unsafe { w_ptr.add(CHUNKS_OUT4 * 16) };
    }
    let zero = vdupq_n_f32(0.0);
    for j in 0..CHUNKS_OUT4 {
        let (es, eb, sc) = unsafe {
            (
                vld1q_f32(eff_scale.as_ptr().add(j * 4)),
                vld1q_f32(eff_bias.as_ptr().add(j * 4)),
                if RES_ADD {
                    vld1q_f32(scale.as_ptr().add(j * 4))
                } else {
                    zero
                },
            )
        };
        for (q, acc_q) in acc.iter().enumerate() {
            let base = at[q] * c_out + j * 4;
            let pre = vfmaq_f32(eb, vcvtq_f32_s32(acc_q[j]), es);
            let relu = vmaxnmq_f32(pre, zero);
            unsafe {
                if RES_ADD {
                    let sk = vld1q_f32(skip_ptr.add(base));
                    vst1q_f32(out_ptr.add(base), vfmaq_f32(sk, sc, relu));
                } else {
                    vst1q_f32(out_ptr.add(base), relu);
                }
            }
        }
    }
}

/// Quantize one row of floats into symmetric `i16`, returning the scale.
#[target_feature(enable = "neon")]
unsafe fn quantize_row_i16(input: &[f32], max_abs: f32, q_ptr: *mut i16) {
    let n = input.len();
    let inv = I16_QMAX / max_abs;
    let vinv = vdupq_n_f32(inv);
    let vmax = vdupq_n_s32(I16_QMAX as i32);
    let vmin = vdupq_n_s32(-(I16_QMAX as i32));
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let lo = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input.as_ptr().add(i)), vinv));
            let hi = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(input.as_ptr().add(i + 4)), vinv));
            let lo = vminq_s32(vmaxq_s32(lo, vmin), vmax);
            let hi = vminq_s32(vmaxq_s32(hi, vmin), vmax);
            vst1q_s16(q_ptr.add(i), vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)));
        }
        i += 8;
    }
    while i < n {
        let q = (unsafe { *input.get_unchecked(i) } * inv)
            .round()
            .clamp(-I16_QMAX, I16_QMAX) as i16;
        unsafe { *q_ptr.add(i) = q };
        i += 1;
    }
}

/// One row of a stem projection through symmetric `i16` weights and NEON
/// `vmlal_s16`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn conv_relu_i16<
    const INPUTS: usize,
    const CHUNKS_OUT8: usize,
    const PIX: usize,
>(
    input: &[f32],
    bias: &[f32],
    repeats: u64,
    quant: &QuantI16,
    out: &mut [f32],
) -> bool {
    let c_out = CHUNKS_OUT8 * 8;
    let n_pixels = out.len() / c_out;
    if n_pixels == 0 {
        return true;
    }
    let n_elems = n_pixels * INPUTS;
    if n_elems > Q_STACK_CAP {
        return false;
    }
    let input = &input[..n_elems];
    let mut max_abs = 0.0f32;
    let mut i = 0usize;
    while i + 8 <= n_elems {
        let (a, b) = unsafe {
            (
                vabsq_f32(vld1q_f32(input.as_ptr().add(i))),
                vabsq_f32(vld1q_f32(input.as_ptr().add(i + 4))),
            )
        };
        let m = unsafe { vmaxq_f32(a, b) };
        max_abs = max_abs.max(unsafe { vmaxvq_f32(m) });
        i += 8;
    }
    while i < n_elems {
        let v = input[i];
        if !v.is_finite() {
            return false;
        }
        max_abs = max_abs.max(v.abs());
        i += 1;
    }
    if !max_abs.is_finite() {
        return false;
    }
    if max_abs == 0.0 {
        let out_ptr = out.as_mut_ptr();
        for p in 0..n_pixels {
            for (co, &b) in bias.iter().enumerate() {
                unsafe {
                    *out_ptr.add(p * c_out + co) = b.max(0.0);
                }
            }
        }
        return true;
    }
    let mut q_stack = std::mem::MaybeUninit::<[i16; Q_STACK_CAP]>::uninit();
    let q_ptr = q_stack.as_mut_ptr().cast::<i16>();
    unsafe { quantize_row_i16(input, max_abs, q_ptr) };
    let q_buf: &[i16] = unsafe { std::slice::from_raw_parts(q_ptr, n_elems) };
    let x_scale = max_abs / I16_QMAX;
    let mut eff_scale = [0.0f32; 48];
    for co in 0..c_out {
        eff_scale[co] = x_scale * quant.w_scale[co];
    }
    let mut columns = Columns::new(n_pixels, repeats);
    while let Some(at) = columns.next::<PIX>() {
        unsafe {
            conv_relu_i16_block::<INPUTS, CHUNKS_OUT8, PIX>(
                q_buf, at, bias, &eff_scale, &quant.w, out,
            );
        }
    }
    true
}

macro_rules! define_sdot_lane {
    ($name:ident, $lane:literal) => {
        #[target_feature(enable = "neon,dotprod")]
        #[inline]
        unsafe fn $name(
            acc: int32x4_t,
            weights: int8x16_t,
            input: int8x16_t,
        ) -> int32x4_t {
            let mut out = acc;
            unsafe {
                std::arch::asm!(
                    concat!("sdot {0:v}.4s, {1:v}.16b, {2:v}.4b[", $lane, "]"),
                    inout(vreg) out,
                    in(vreg) weights,
                    in(vreg) input,
                    options(nomem, nostack)
                );
            }
            out
        }
    };
}
define_sdot_lane!(sdot_lane0, "0");
define_sdot_lane!(sdot_lane1, "1");
define_sdot_lane!(sdot_lane2, "2");
define_sdot_lane!(sdot_lane3, "3");

/// Contiguous-pixel variant of [`conv1x1_neon_dotprod_block`].
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn conv1x1_neon_dotprod_block_contig<
    const CHUNKS_IN4: usize,
    const CHUNKS_OUT4: usize,
    const PIX: usize,
    const RES_ADD: bool,
>(
    q_in: &[i8],
    skip: &[f32],
    p_start: usize,
    w_packed: &[i8],
    eff_scale: &[f32],
    eff_bias: &[f32],
    scale: &[f32],
    out: &mut [f32],
) {
    let c_in = CHUNKS_IN4 * 4;
    let c_out = CHUNKS_OUT4 * 4;
    let q_base = unsafe { q_in.as_ptr().add(p_start * c_in) };
    let w_base = w_packed.as_ptr();
    let skip_ptr = skip.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let mut acc = [[vdupq_n_s32(0); CHUNKS_OUT4]; PIX];
    let mut block = 0usize;
    while block * 16 < c_in {
        let base = block * 16;
        let rem = c_in - base;
        let mut qv = [vdupq_n_s8(0); PIX];
        for (q, slot) in qv.iter_mut().enumerate() {
            let ptr = unsafe { q_base.add(q * c_in + base) };
            *slot = if rem >= 16 {
                unsafe { vld1q_s8(ptr) }
            } else {
                unsafe { vcombine_s8(vld1_s8(ptr), vdup_n_s8(0)) }
            };
        }
        macro_rules! lanes {
            ($lane:literal, $dot:ident) => {{
                let k4 = block * 4 + $lane;
                if k4 < CHUNKS_IN4 {
                    let wp = unsafe { w_base.add(k4 * CHUNKS_OUT4 * 16) };
                    for j in 0..CHUNKS_OUT4 {
                        let wj = unsafe { vld1q_s8(wp.add(j * 16)) };
                        for (px, acc_q) in acc.iter_mut().enumerate() {
                            acc_q[j] = unsafe { $dot(acc_q[j], wj, qv[px]) };
                        }
                    }
                }
            }};
        }
        lanes!(0, sdot_lane0);
        lanes!(1, sdot_lane1);
        lanes!(2, sdot_lane2);
        lanes!(3, sdot_lane3);
        block += 1;
    }
    let zero = vdupq_n_f32(0.0);
    for j in 0..CHUNKS_OUT4 {
        let (es, eb, sc) = unsafe {
            (
                vld1q_f32(eff_scale.as_ptr().add(j * 4)),
                vld1q_f32(eff_bias.as_ptr().add(j * 4)),
                if RES_ADD {
                    vld1q_f32(scale.as_ptr().add(j * 4))
                } else {
                    zero
                },
            )
        };
        for (q, acc_q) in acc.iter().enumerate() {
            let base = (p_start + q) * c_out + j * 4;
            let pre = vfmaq_f32(eb, vcvtq_f32_s32(acc_q[j]), es);
            let relu = vmaxnmq_f32(pre, zero);
            unsafe {
                if RES_ADD {
                    let sk = vld1q_f32(skip_ptr.add(base));
                    vst1q_f32(out_ptr.add(base), vfmaq_f32(sk, sc, relu));
                } else {
                    vst1q_f32(out_ptr.add(base), relu);
                }
            }
        }
    }
}

/// One row of a stem projection with fixed-point `i16` activations and
/// pre-scaled weights.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn conv_relu_i16_prequant<
    const INPUTS: usize,
    const CHUNKS_OUT8: usize,
    const PIX: usize,
>(
    q_in: &[i16],
    bias: &[f32],
    repeats: u64,
    quant: &QuantI16,
    out: &mut [f32],
) -> bool {
    let c_out = CHUNKS_OUT8 * 8;
    let n_pixels = out.len() / c_out;
    if n_pixels == 0 {
        return true;
    }
    assert_eq!(q_in.len(), n_pixels * INPUTS);
    let mut eff_scale = [0.0f32; 48];
    eff_scale[..c_out].copy_from_slice(&quant.w_scale[..c_out]);
    let mut columns = Columns::new(n_pixels, repeats);
    while let Some(at) = columns.next::<PIX>() {
        unsafe {
            conv_relu_i16_block::<INPUTS, CHUNKS_OUT8, PIX>(
                q_in, at, bias, &eff_scale, &quant.w, out,
            );
        }
    }
    true
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_relu_i16_block<const INPUTS: usize, const CHUNKS_OUT8: usize, const PIX: usize>(
    q_in: &[i16],
    at: [usize; PIX],
    bias: &[f32],
    eff_scale: &[f32],
    w: &[i16],
    out: &mut [f32],
) {
    let c_out = CHUNKS_OUT8 * 8;
    let zero = vdupq_n_s32(0);
    let mut acc_lo = [[zero; CHUNKS_OUT8]; PIX];
    let mut acc_hi = [[zero; CHUNKS_OUT8]; PIX];
    let q_base = q_in.as_ptr();
    let w_base = w.as_ptr();
    for ci in 0..INPUTS {
        let mut xs = [vdupq_n_s16(0); PIX];
        for (px, slot) in xs.iter_mut().enumerate() {
            let q = unsafe { *q_base.add(at[px] * INPUTS + ci) };
            *slot = vdupq_n_s16(q);
        }
        for g in 0..CHUNKS_OUT8 {
            let wv = unsafe { vld1q_s16(w_base.add(ci * c_out + g * 8)) };
            let wlo = vget_low_s16(wv);
            for (px, &xv) in xs.iter().enumerate() {
                acc_lo[px][g] = vmlal_s16(acc_lo[px][g], vget_low_s16(xv), wlo);
                acc_hi[px][g] = vmlal_high_s16(acc_hi[px][g], xv, wv);
            }
        }
    }
    let out_ptr = out.as_mut_ptr();
    let zero_f = vdupq_n_f32(0.0);
    for px in 0..PIX {
        let base = at[px] * c_out;
        for g in 0..CHUNKS_OUT8 {
            let co = g * 8;
            unsafe {
                let es_lo = vld1q_f32(eff_scale.as_ptr().add(co));
                let es_hi = vld1q_f32(eff_scale.as_ptr().add(co + 4));
                let b_lo = vld1q_f32(bias.as_ptr().add(co));
                let b_hi = vld1q_f32(bias.as_ptr().add(co + 4));
                let lo = vfmaq_f32(b_lo, vcvtq_f32_s32(acc_lo[px][g]), es_lo);
                let hi = vfmaq_f32(b_hi, vcvtq_f32_s32(acc_hi[px][g]), es_hi);
                let lo = vmaxnmq_f32(lo, zero_f);
                let hi = vmaxnmq_f32(hi, zero_f);
                vst1q_f32(out_ptr.add(base + co), lo);
                vst1q_f32(out_ptr.add(base + co + 4), hi);
            }
        }
    }
}

/// One row of a pointwise 1x1 projection with ReLU through shifted
/// `i8 x i8` dotprod.
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
pub(super) unsafe fn conv_relu_i8<
    const CHUNKS_IN4: usize,
    const CHUNKS_OUT4: usize,
    const PIX: usize,
>(
    input: &[f32],
    bias: &[f32],
    repeats: u64,
    quant: QuantRefs<'_>,
    out: &mut [f32],
) -> bool {
    let c_in = CHUNKS_IN4 * 4;
    let c_out = CHUNKS_OUT4 * 4;
    let n_pixels = out.len() / c_out;
    if n_pixels == 0 {
        return true;
    }
    let n_elems = n_pixels * c_in;
    if n_elems > Q_STACK_CAP {
        return false;
    }
    let input = &input[..n_elems];
    let in_ptr = input.as_ptr();
    let first = unsafe { vld1q_f32(in_ptr) };
    let (mut vmin0, mut vmax0, mut vmin1, mut vmax1) = (first, first, first, first);
    let mut i = 0usize;
    while i + 8 <= n_elems {
        unsafe {
            let x0 = vld1q_f32(in_ptr.add(i));
            let x1 = vld1q_f32(in_ptr.add(i + 4));
            vmin0 = vminq_f32(vmin0, x0);
            vmax0 = vmaxq_f32(vmax0, x0);
            vmin1 = vminq_f32(vmin1, x1);
            vmax1 = vmaxq_f32(vmax1, x1);
        }
        i += 8;
    }
    let x_min = unsafe { vminvq_f32(vminq_f32(vmin0, vmin1)) };
    let x_max = unsafe { vmaxvq_f32(vmaxq_f32(vmax0, vmax1)) };
    let range = x_max - x_min;
    if !x_min.is_finite() || !x_max.is_finite() || !range.is_finite() {
        return false;
    }
    let x_scale = range * (1.0 / 255.0);
    let inv_scale = 255.0 / range;
    if range <= 0.0 || !inv_scale.is_finite() || x_scale == 0.0 {
        let vxmin = unsafe { vdupq_n_f32(x_min) };
        let zero = unsafe { vdupq_n_f32(0.0) };
        let mut c_val = [zero; CHUNKS_OUT4];
        for (j, slot) in c_val.iter_mut().enumerate() {
            unsafe {
                let b = vld1q_f32(bias.as_ptr().add(j * 4));
                let cs = vld1q_f32(quant.w_col_sum_scaled.as_ptr().add(j * 4));
                *slot = vmaxnmq_f32(vfmaq_f32(b, vxmin, cs), zero);
            }
        }
        let out_ptr = out.as_mut_ptr();
        for p in 0..n_pixels {
            let base = p * c_out;
            for (j, &val) in c_val.iter().enumerate() {
                unsafe { vst1q_f32(out_ptr.add(base + j * 4), val) };
            }
        }
        return true;
    }
    let off = (-f64::from(x_min) * f64::from(inv_scale)) as f32;
    if !off.is_finite() || off.abs() >= QUANT_OFF_SAFE_MAX {
        return false;
    }
    let mut q_stack = std::mem::MaybeUninit::<[i8; Q_STACK_CAP]>::uninit();
    let q_ptr = q_stack.as_mut_ptr().cast::<i8>();
    let q_buf: &[i8] = unsafe {
        quantize_row_i8(input, n_elems, inv_scale, off, q_ptr);
        std::slice::from_raw_parts(q_ptr, n_elems)
    };
    let x_scale_v = unsafe { vdupq_n_f32(x_scale) };
    let x_bias_v = unsafe { vdupq_n_f32(x_min + 128.0 * x_scale) };
    let mut eff_scale = [0.0f32; 48];
    let mut eff_bias = [0.0f32; 48];
    for j in 0..CHUNKS_OUT4 {
        unsafe {
            let ws = vld1q_f32(quant.w_scale.as_ptr().add(j * 4));
            let cs = vld1q_f32(quant.w_col_sum_scaled.as_ptr().add(j * 4));
            let b = vld1q_f32(bias.as_ptr().add(j * 4));
            vst1q_f32(eff_scale.as_mut_ptr().add(j * 4), vmulq_f32(x_scale_v, ws));
            vst1q_f32(eff_bias.as_mut_ptr().add(j * 4), vfmaq_f32(b, x_bias_v, cs));
        }
    }
    if repeats == 0 {
        let mut p = 0usize;
        while p + PIX <= n_pixels {
            unsafe {
                conv1x1_neon_dotprod_block_contig::<CHUNKS_IN4, CHUNKS_OUT4, PIX, false>(
                    q_buf,
                    &[],
                    p,
                    quant.w_packed,
                    &eff_scale,
                    &eff_bias,
                    &[],
                    out,
                );
            }
            p += PIX;
        }
        while p < n_pixels {
            unsafe {
                conv1x1_neon_dotprod_block_contig::<CHUNKS_IN4, CHUNKS_OUT4, 1, false>(
                    q_buf,
                    &[],
                    p,
                    quant.w_packed,
                    &eff_scale,
                    &eff_bias,
                    &[],
                    out,
                );
            }
            p += 1;
        }
    } else {
        let mut columns = Columns::new(n_pixels, repeats);
        while let Some(at) = columns.next::<PIX>() {
            unsafe {
                conv1x1_neon_dotprod_block::<CHUNKS_IN4, CHUNKS_OUT4, PIX, false>(
                    q_buf,
                    &[],
                    at,
                    quant.w_packed,
                    &eff_scale,
                    &eff_bias,
                    &[],
                    out,
                );
            }
        }
    }
    true
}

/// One row of a residual 1x1 conv through shifted `i8 x i8` dotprod.
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
pub(super) unsafe fn conv_relu_residual_i8<const CHUNKS4: usize, const PIX: usize>(
    input: &[f32],
    bias: &[f32],
    skip: &[f32],
    scale: &[f32],
    repeats: u64,
    quant: QuantRefs<'_>,
    bounds: Option<(f32, f32)>,
    out: &mut [f32],
) -> bool {
    let c_in = CHUNKS4 * 4;
    let c_out = CHUNKS4 * 4;
    let n_pixels = out.len() / c_in;
    if n_pixels == 0 {
        return true;
    }
    let n_elems = n_pixels * c_in;
    if n_elems > Q_STACK_CAP {
        return false;
    }
    let input = &input[..n_elems];
    let (x_min, x_max) = match bounds {
        Some(bounds) => bounds,
        None => {
            let in_ptr = input.as_ptr();
            let first = unsafe { vld1q_f32(in_ptr) };
            let (mut vmin0, mut vmax0, mut vmin1, mut vmax1) = (first, first, first, first);
            let mut i = 0usize;
            while i + 8 <= n_elems {
                unsafe {
                    let x0 = vld1q_f32(in_ptr.add(i));
                    let x1 = vld1q_f32(in_ptr.add(i + 4));
                    vmin0 = vminq_f32(vmin0, x0);
                    vmax0 = vmaxq_f32(vmax0, x0);
                    vmin1 = vminq_f32(vmin1, x1);
                    vmax1 = vmaxq_f32(vmax1, x1);
                }
                i += 8;
            }
            let mut min = unsafe { vminvq_f32(vminq_f32(vmin0, vmin1)) };
            let mut max = unsafe { vmaxvq_f32(vmaxq_f32(vmax0, vmax1)) };
            while i < n_elems {
                let value = input[i];
                min = min.min(value);
                max = max.max(value);
                i += 1;
            }
            (min, max)
        }
    };
    let range = x_max - x_min;
    if !x_min.is_finite() || !x_max.is_finite() || !range.is_finite() {
        return false;
    }
    let x_scale = range * (1.0 / 255.0);
    let inv_scale = 255.0 / range;
    if range <= 0.0 || !inv_scale.is_finite() || x_scale == 0.0 {
        let vxmin = unsafe { vdupq_n_f32(x_min) };
        let zero = unsafe { vdupq_n_f32(0.0) };
        let mut c_val = [zero; CHUNKS4];
        for (j, slot) in c_val.iter_mut().enumerate() {
            unsafe {
                let b = vld1q_f32(bias.as_ptr().add(j * 4));
                let cs = vld1q_f32(quant.w_col_sum_scaled.as_ptr().add(j * 4));
                let v = vmaxnmq_f32(vfmaq_f32(b, vxmin, cs), zero);
                let sc = vld1q_f32(scale.as_ptr().add(j * 4));
                *slot = vmulq_f32(sc, v);
            }
        }
        let skip_ptr = skip.as_ptr();
        let out_ptr = out.as_mut_ptr();
        for p in 0..n_pixels {
            let base = p * c_out;
            for (j, &val) in c_val.iter().enumerate() {
                unsafe {
                    let sk = vld1q_f32(skip_ptr.add(base + j * 4));
                    vst1q_f32(out_ptr.add(base + j * 4), vaddq_f32(sk, val));
                }
            }
        }
        return true;
    }
    let off = (-f64::from(x_min) * f64::from(inv_scale)) as f32;
    if !off.is_finite() || off.abs() >= QUANT_OFF_SAFE_MAX {
        return false;
    }
    let mut q_stack = std::mem::MaybeUninit::<[i8; Q_STACK_CAP]>::uninit();
    let q_ptr = q_stack.as_mut_ptr().cast::<i8>();
    let q_buf: &[i8] = unsafe {
        quantize_row_i8(input, n_elems, inv_scale, off, q_ptr);
        std::slice::from_raw_parts(q_ptr, n_elems)
    };
    let x_scale_v = unsafe { vdupq_n_f32(x_scale) };
    let x_bias_v = unsafe { vdupq_n_f32(x_min + 128.0 * x_scale) };
    let mut eff_scale = [0.0f32; 48];
    let mut eff_bias = [0.0f32; 48];
    for j in 0..CHUNKS4 {
        unsafe {
            let ws = vld1q_f32(quant.w_scale.as_ptr().add(j * 4));
            let cs = vld1q_f32(quant.w_col_sum_scaled.as_ptr().add(j * 4));
            let b = vld1q_f32(bias.as_ptr().add(j * 4));
            vst1q_f32(eff_scale.as_mut_ptr().add(j * 4), vmulq_f32(x_scale_v, ws));
            vst1q_f32(eff_bias.as_mut_ptr().add(j * 4), vfmaq_f32(b, x_bias_v, cs));
        }
    }
    if repeats == 0 {
        let mut p = 0usize;
        while p + PIX <= n_pixels {
            unsafe {
                conv1x1_neon_dotprod_block_contig::<CHUNKS4, CHUNKS4, PIX, true>(
                    q_buf,
                    skip,
                    p,
                    quant.w_packed,
                    &eff_scale,
                    &eff_bias,
                    scale,
                    out,
                );
            }
            p += PIX;
        }
        while p < n_pixels {
            unsafe {
                conv1x1_neon_dotprod_block_contig::<CHUNKS4, CHUNKS4, 1, true>(
                    q_buf,
                    skip,
                    p,
                    quant.w_packed,
                    &eff_scale,
                    &eff_bias,
                    scale,
                    out,
                );
            }
            p += 1;
        }
    } else {
        let mut columns = Columns::new(n_pixels, repeats);
        while let Some(at) = columns.next::<PIX>() {
            unsafe {
                conv1x1_neon_dotprod_block::<CHUNKS4, CHUNKS4, PIX, true>(
                    q_buf,
                    skip,
                    at,
                    quant.w_packed,
                    &eff_scale,
                    &eff_bias,
                    scale,
                    out,
                );
            }
        }
    }
    true
}

/// One row of the separable integer high-pass distance over 64 blocks.
///
/// `above`, `here`, and `below` are the three padded `D_ROW` difference rows;
/// `out` has 64 interleaved triples.  `inside` is the interior neighbourhood
/// size (6 at the top/bottom edge, 9 otherwise).
#[target_feature(enable = "neon")]
pub(super) unsafe fn high_pass_row(
    above: &[i32],
    here: &[i32],
    below: &[i32],
    inside: i32,
    out: &mut [i32],
) {
    const D_ROW: usize = 66 * 3;
    const OUT: usize = 64 * 3;
    assert!(above.len() >= D_ROW && here.len() >= D_ROW && below.len() >= D_ROW);
    assert_eq!(out.len(), OUT);
    unsafe {
        let mut column = [0i32; D_ROW];
        let mut i = 0usize;
        while i + 4 <= D_ROW {
            let a = vld1q_s32(above.as_ptr().add(i));
            let h = vld1q_s32(here.as_ptr().add(i));
            let b = vld1q_s32(below.as_ptr().add(i));
            vst1q_s32(column.as_mut_ptr().add(i), vaddq_s32(vaddq_s32(a, h), b));
            i += 4;
        }
        while i < D_ROW {
            column[i] = above[i] + here[i] + below[i];
            i += 1;
        }
        let count = vdupq_n_s32(inside);
        let factor = vdupq_n_s32(36 / inside);
        let mut i = 0usize;
        while i + 4 <= OUT {
            let c0 = vld1q_s32(column.as_ptr().add(i));
            let c1 = vld1q_s32(column.as_ptr().add(i + 3));
            let c2 = vld1q_s32(column.as_ptr().add(i + 6));
            let sum = vaddq_s32(vaddq_s32(c0, c1), c2);
            let h = vld1q_s32(here.as_ptr().add(i + 3));
            let diff = vsubq_s32(vmulq_s32(count, h), sum);
            let value = vmulq_s32(vabsq_s32(diff), factor);
            vst1q_s32(out.as_mut_ptr().add(i), value);
            i += 4;
        }
        let rows = inside / 3;
        let edge_count = rows * 2;
        let edge_factor = 36 / edge_count;
        let distance_edge = |i: usize| {
            let sum = column[i] + column[i + 3] + column[i + 6];
            (edge_count * here[i + 3] - sum).abs() * edge_factor
        };
        for i in [0, 1, 2, OUT - 3, OUT - 2, OUT - 1] {
            out[i] = distance_edge(i);
        }
    }
}

/// See [`RowMoments`].
#[target_feature(enable = "neon")]
pub(super) fn moments_row(facts: &[Facts; TILE_BLOCKS]) -> RowMoments {
    // `(r, g, b, r, g, r)` minus `(0, 0, 0, g, b, b)`, as bytes of the pixel
    // sums.  Indices out of range give zeros.
    const OF: [u8; 16] = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 0, 1, 99, 99, 99, 99];
    const FROM: [u8; 16] = [99, 99, 99, 99, 99, 99, 2, 3, 4, 5, 4, 5, 99, 99, 99, 99];
    // SAFETY: both tables are sixteen bytes long.
    let (of, from) = unsafe { (vld1q_u8(OF.as_ptr()), vld1q_u8(FROM.as_ptr())) };
    let mut sums = [vdupq_n_s32(0); 2];
    let mut squares = [vdupq_n_s32(0); 2];
    // 64 ranges of at most 510 fit in `i16`.
    let mut ranges = vdupq_n_s16(0);
    let mut largest = [vdupq_n_s16(0); 2];
    let mut repeats = 0u64;
    let mut before = [vdupq_n_s16(0); 2];
    let mut green_range = 0;
    for (x, facts) in facts.iter().enumerate() {
        let small = facts.small.as_flattened();
        // The first and the last eight of twelve values.
        // SAFETY: twelve values are readable.
        let [low, high] = [0, 4].map(|at| unsafe { vld1q_s16(small.as_ptr().add(at)) });
        let bytes = vreinterpretq_u8_s16(low);
        let pick = |table| vreinterpretq_s16_u8(vqtbl1q_u8(bytes, table));
        let values = vsubq_s16(pick(of), pick(from));
        sums[0] = vaddw_s16(sums[0], vget_low_s16(values));
        sums[1] = vaddw_high_s16(sums[1], values);
        squares[0] = vmlal_s16(squares[0], vget_low_s16(values), vget_low_s16(values));
        squares[1] = vmlal_high_s16(squares[1], values, values);
        // `max_d - min_d` in the low three lanes.
        let range = vsubq_s16(vextq_s16::<3>(low, low), vextq_s16::<2>(high, high));
        ranges = vaddq_s16(ranges, range);
        largest[0] = vmaxq_s16(largest[0], vabsq_s16(low));
        largest[1] = vmaxq_s16(largest[1], vabsq_s16(high));
        // Whether a block is solid, and its colour, follows from the rest.
        let changed = vorrq_s16(veorq_s16(low, before[0]), veorq_s16(high, before[1]));
        let same =
            vmaxvq_u32(vreinterpretq_u32_s16(changed)) == 0 && facts.green_range == green_range;
        repeats |= u64::from(same) << x;
        (before, green_range) = ([low, high], facts.green_range);
    }
    let mut lanes = [[0i32; 8]; 2];
    let mut range_lanes = [0i16; 8];
    let mut largest_lanes = [[0i16; 8]; 2];
    // SAFETY: every destination is as wide as its vectors.
    unsafe {
        for (lanes, values) in lanes.iter_mut().zip([sums, squares]) {
            vst1q_s32(lanes.as_mut_ptr(), values[0]);
            vst1q_s32(lanes.as_mut_ptr().add(4), values[1]);
        }
        vst1q_s16(range_lanes.as_mut_ptr(), ranges);
        for (lanes, largest) in largest_lanes.iter_mut().zip(largest) {
            vst1q_s16(lanes.as_mut_ptr(), largest);
        }
    }
    RowMoments {
        sums: std::array::from_fn(|i| lanes[0][i]),
        squares: std::array::from_fn(|i| lanes[1][i]),
        ranges: std::array::from_fn(|i| range_lanes[i]),
        // `max_d` and `min_d`: the last five of the first eight values, and
        // the fifth of the last eight.
        chroma: largest_lanes[0][3..]
            .iter()
            .fold(largest_lanes[1][4], |largest, &value| largest.max(value)),
        repeats: repeats & !1,
    }
}

/// See [`super::struct_inputs_row`].
///
/// # Safety
///
/// Caller guarantees per block in `facts` one entry in `struct_max`, three in
/// `d` and `high_pass` and 29 in `out`, for at most 64 blocks.
#[target_feature(enable = "neon")]
pub(super) unsafe fn struct_inputs_row(
    facts: &[Facts],
    struct_max: &[[f32; 8]],
    d: &[i32],
    high_pass: &[i32],
    [i0, i1, i2]: [f32; 3],
    repeats: u64,
    out: &mut [f32],
) {
    let limit = vdupq_n_f32(SOFT_CLAMP);
    let mut columns = Columns::new(facts.len(), repeats);
    // SAFETY: the arrays are four values long.
    let (units, inv_deviation) = unsafe {
        (
            vld1q_f32([INV_4080, INV_4080, INV_4080, INV_255].as_ptr()),
            vld1q_f32([i0, i1, i2, 0.0].as_ptr()),
        )
    };
    while let Some([x]) = columns.next::<1>() {
        let small = facts[x].small.as_flattened();
        // SAFETY: twelve values are readable, `triple` reads three, and every
        // store ends at or before the 29th value and overwrites what the one
        // before it had to spare.
        unsafe {
            let triple = |from: &[i32]| {
                let from = from.as_ptr().add(x * 3);
                vcvtq_f32_s32(vcombine_s32(vld1_s32(from), vld1_dup_s32(from.add(2))))
            };
            let wide = |at: usize| vcvtq_f32_s32(vmovl_s16(vld1_s16(small.as_ptr().add(at))));
            let first = vmulq_f32(wide(0), units);
            let luma = LUMA[0] * vgetq_lane_f32::<0>(first)
                + LUMA[1] * vgetq_lane_f32::<1>(first)
                + LUMA[2] * vgetq_lane_f32::<2>(first);

            let d = vmulq_n_f32(triple(d), INV_4080);
            let ratio = vmulq_f32(d, inv_deviation);
            let clamped = vdivq_f32(vmulq_f32(limit, ratio), vaddq_f32(vabsq_f32(ratio), limit));

            let out = out.as_mut_ptr().add(x * 29);
            vst1q_f32(out, first);
            vst1q_f32(out.add(4), vmulq_n_f32(wide(4), INV_255));
            vst1q_f32(out.add(8), vmulq_n_f32(wide(8), INV_255));
            vst1q_f32(out.add(12), vmulq_n_f32(d, luma));
            vst1q_f32(out.add(15), vmulq_n_f32(triple(high_pass), HIGH_PASS_UNIT));
            vst1q_f32(out.add(18), clamped);
            vst1q_f32(out.add(21), vld1q_f32(struct_max[x].as_ptr()));
            vst1q_f32(out.add(25), vld1q_f32(struct_max[x].as_ptr().add(4)));
        }
    }
}

/// Per-channel maximum and mean over `data`, preserving ascending per-channel
/// summation order.
#[target_feature(enable = "neon")]
pub(super) unsafe fn max_mean<const VECS4: usize>(
    data: &[f32],
    max: &mut [f32],
    mean: &mut [f32],
) -> bool {
    let channels = VECS4 * 4;
    if mean.len() < channels || max.len() < channels || !data.len().is_multiple_of(channels) {
        return false;
    }
    let pixels = data.len() / channels;
    if pixels == 0 {
        return false;
    }
    let mut max_v = [vdupq_n_f32(f32::NEG_INFINITY); VECS4];
    let mut sum_v = [vdupq_n_f32(0.0); VECS4];
    for pixel in data.chunks_exact(channels) {
        for g in 0..VECS4 {
            let v = unsafe { vld1q_f32(pixel.as_ptr().add(g * 4)) };
            max_v[g] = vmaxnmq_f32(max_v[g], v);
            sum_v[g] = vaddq_f32(sum_v[g], v);
        }
    }
    let inv = vdupq_n_f32(1.0 / pixels as f32);
    for g in 0..VECS4 {
        unsafe {
            vst1q_f32(max.as_mut_ptr().add(g * 4), max_v[g]);
            vst1q_f32(mean.as_mut_ptr().add(g * 4), vmulq_f32(sum_v[g], inv));
        }
    }
    true
}

/// Per-channel population standard deviation over `data`, preserving
/// ascending per-channel summation order.
#[target_feature(enable = "neon")]
pub(super) unsafe fn deviation<const VECS4: usize>(
    data: &[f32],
    mean: &[f32],
    out: &mut [f32],
) -> bool {
    let channels = VECS4 * 4;
    if mean.len() < channels || out.len() < channels || !data.len().is_multiple_of(channels) {
        return false;
    }
    let pixels = data.len() / channels;
    if pixels == 0 {
        return false;
    }
    let mut mean_v = [vdupq_n_f32(0.0); VECS4];
    for (g, slot) in mean_v.iter_mut().enumerate() {
        *slot = unsafe { vld1q_f32(mean.as_ptr().add(g * 4)) };
    }
    let mut sum_v = [vdupq_n_f32(0.0); VECS4];
    for pixel in data.chunks_exact(channels) {
        for g in 0..VECS4 {
            let d = vsubq_f32(unsafe { vld1q_f32(pixel.as_ptr().add(g * 4)) }, mean_v[g]);
            sum_v[g] = vaddq_f32(sum_v[g], vmulq_f32(d, d));
        }
    }
    let inv = vdupq_n_f32(1.0 / pixels as f32);
    for (g, &sum) in sum_v.iter().enumerate() {
        let std = vsqrtq_f32(vmulq_f32(sum, inv));
        unsafe { vst1q_f32(out.as_mut_ptr().add(g * 4), std) };
    }
    true
}

/// Per-channel mean of the `K` largest values, vectorized over channels.
#[target_feature(enable = "neon")]
pub(super) unsafe fn top_mean<const K: usize>(
    data: &[f32],
    channels: usize,
    out: &mut [f32],
) -> bool {
    if channels == 0
        || !channels.is_multiple_of(4)
        || out.len() < channels
        || !data.len().is_multiple_of(channels)
    {
        return false;
    }
    let pixels = data.len() / channels;
    if pixels == 0 {
        return false;
    }
    for g in 0..channels / 4 {
        let mut top = [vdupq_n_f32(f32::NEG_INFINITY); K];
        for pixel in data.chunks_exact(channels) {
            let mut value = unsafe { vld1q_f32(pixel.as_ptr().add(g * 4)) };
            for rank in &mut top {
                let held = *rank;
                let greater = vcgtq_f32(value, held);
                *rank = vbslq_f32(greater, value, held);
                value = vbslq_f32(greater, held, value);
            }
        }
        let mut sum = vdupq_n_f32(0.0);
        for rank in top {
            sum = vaddq_f32(sum, rank);
        }
        let value = vmulq_n_f32(sum, 1.0 / K as f32);
        unsafe { vst1q_f32(out.as_mut_ptr().add(g * 4), value) };
    }
    true
}

/// Add every `size` pixels of `row` to one pixel of `out`, vectorized over
/// channel groups while keeping ascending pixel order per channel.
#[target_feature(enable = "neon")]
pub(super) unsafe fn pool_row(row: &[f32], size: usize, channels: usize, out: &mut [f32]) -> bool {
    if !matches!(channels, 16 | 24 | 32 | 48)
        || size == 0
        || !row.len().is_multiple_of(size * channels)
        || !out.len().is_multiple_of(channels)
        || out.len() / channels != row.len() / (size * channels)
    {
        return false;
    }
    for (out_px, chunk) in out
        .chunks_exact_mut(channels)
        .zip(row.chunks_exact(size * channels))
    {
        for g in (0..channels).step_by(4) {
            let mut acc = unsafe { vld1q_f32(out_px.as_ptr().add(g)) };
            for pixel in chunk.chunks_exact(channels) {
                acc = vaddq_f32(acc, unsafe { vld1q_f32(pixel.as_ptr().add(g)) });
            }
            unsafe { vst1q_f32(out_px.as_mut_ptr().add(g), acc) };
        }
    }
    true
}

/// Multiply a row by a uniform factor in place.
#[target_feature(enable = "neon")]
pub(super) unsafe fn scale_row(data: &mut [f32], factor: f32) {
    let factor_v = vdupq_n_f32(factor);
    let (chunks, tail) = data.as_chunks_mut::<4>();
    for chunk in chunks {
        unsafe {
            let value = vld1q_f32(chunk.as_ptr());
            vst1q_f32(chunk.as_mut_ptr(), vmulq_f32(value, factor_v));
        }
    }
    for value in tail {
        *value *= factor;
    }
}

const EXP_MIN_X: f32 = -87.336_55;
const EXP_LOG2E: f32 = std::f32::consts::LOG2_E;
const EXP_LN2_HI: f32 = 0.693_145_75;
const EXP_LN2_LO: f32 = 1.428_606_8e-6;
const EXP_C6: f32 = 1.388_888_9e-3;
const EXP_C5: f32 = 8.333_334e-3;
const EXP_C4: f32 = 4.166_666_8e-2;
const EXP_C3: f32 = 1.666_666_7e-1;
const EXP_C2: f32 = 0.5;

/// `e^x` for `x` up to 88, and zero below -87.3.
#[inline]
#[target_feature(enable = "neon")]
fn exp(x: float32x4_t) -> float32x4_t {
    let vmin = vdupq_n_f32(EXP_MIN_X);
    let in_range = vcgeq_f32(x, vmin);
    let xc = vmaxq_f32(x, vmin);
    let k = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(EXP_LOG2E)));
    let r = vfmsq_f32(xc, k, vdupq_n_f32(EXP_LN2_HI));
    let r = vfmsq_f32(r, k, vdupq_n_f32(EXP_LN2_LO));
    let one = vdupq_n_f32(1.0);
    let mut p = vdupq_n_f32(EXP_C6);
    p = vfmaq_f32(vdupq_n_f32(EXP_C5), p, r);
    p = vfmaq_f32(vdupq_n_f32(EXP_C4), p, r);
    p = vfmaq_f32(vdupq_n_f32(EXP_C3), p, r);
    p = vfmaq_f32(vdupq_n_f32(EXP_C2), p, r);
    p = vfmaq_f32(one, p, r);
    p = vfmaq_f32(one, p, r);
    let ki = vcvtnq_s32_f32(k);
    let pow2k = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ki, vdupq_n_s32(127))));
    vbslq_f32(in_range, vmulq_f32(pow2k, p), vdupq_n_f32(0.0))
}

/// Per-feature mean, max and min over head patch vectors.
#[target_feature(enable = "neon")]
pub(super) unsafe fn head_patch_stats(
    patches: &[[f32; super::super::backbones::VECTOR]],
    out_mean: &mut [f32; super::super::backbones::VECTOR],
    out_max: &mut [f32; super::super::backbones::VECTOR],
    out_min: &mut [f32; super::super::backbones::VECTOR],
) {
    const VEC_END: usize = 128;
    let first = &patches[0];
    out_mean.copy_from_slice(first);
    out_max.copy_from_slice(first);
    out_min.copy_from_slice(first);
    for p in &patches[1..] {
        let mut d = 0usize;
        while d < VEC_END {
            unsafe {
                let v = vld1q_f32(p.as_ptr().add(d));
                vst1q_f32(
                    out_mean.as_mut_ptr().add(d),
                    vaddq_f32(vld1q_f32(out_mean.as_ptr().add(d)), v),
                );
                vst1q_f32(
                    out_max.as_mut_ptr().add(d),
                    vmaxnmq_f32(vld1q_f32(out_max.as_ptr().add(d)), v),
                );
                vst1q_f32(
                    out_min.as_mut_ptr().add(d),
                    vminnmq_f32(vld1q_f32(out_min.as_ptr().add(d)), v),
                );
            }
            d += 4;
        }
        for d in VEC_END..super::super::backbones::VECTOR {
            let v = p[d];
            out_mean[d] += v;
            out_max[d] = out_max[d].max(v);
            out_min[d] = out_min[d].min(v);
        }
    }
    let inv = vdupq_n_f32(1.0 / patches.len() as f32);
    let mut d = 0usize;
    while d < VEC_END {
        unsafe {
            vst1q_f32(
                out_mean.as_mut_ptr().add(d),
                vmulq_f32(vld1q_f32(out_mean.as_ptr().add(d)), inv),
            );
        }
        d += 4;
    }
    let inv = 1.0 / patches.len() as f32;
    for v in &mut out_mean[VEC_END..] {
        *v *= inv;
    }
}

/// See [`super::silu_in_place`].
#[target_feature(enable = "neon")]
pub(super) fn silu_in_place(values: &mut [[f32; 4]]) {
    for values in values {
        // SAFETY: `values` is as wide as the vector.
        unsafe {
            let x = vld1q_f32(values.as_ptr());
            let power = exp(vminq_f32(vnegq_f32(x), vdupq_n_f32(88.0)));
            let below = vaddq_f32(vdupq_n_f32(1.0), power);
            vst1q_f32(values.as_mut_ptr(), vdivq_f32(x, below));
        }
    }
}

/// See [`super::add_exp_row`].
#[target_feature(enable = "neon")]
pub(super) fn add_exp_row(row: &[f32], alpha: &[f32], extreme: &[f32], sum: &mut [f32]) {
    let (row, row_end) = row.as_chunks::<4>();
    let (alpha, alpha_end) = alpha.as_chunks::<4>();
    let (extreme, extreme_end) = extreme.as_chunks::<4>();
    let (sum, sum_end) = sum.as_chunks_mut::<4>();
    for (((row, alpha), extreme), sum) in row.iter().zip(alpha).zip(extreme).zip(sum) {
        // SAFETY: every array is as wide as the vector.
        unsafe {
            let load = |from: &[f32; 4]| vld1q_f32(from.as_ptr());
            let power = vmulq_f32(load(alpha), vsubq_f32(load(row), load(extreme)));
            let power = exp(vminnmq_f32(power, vdupq_n_f32(0.0)));
            vst1q_f32(sum.as_mut_ptr(), vaddq_f32(load(sum), power));
        }
    }
    for (((row, alpha), extreme), sum) in
        row_end.iter().zip(alpha_end).zip(extreme_end).zip(sum_end)
    {
        *sum += (alpha * (row - extreme)).min(0.0).exp();
    }
}
