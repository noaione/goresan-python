use std::arch::x86_64::*;
use std::mem::MaybeUninit;

use super::super::backbones::{
    BlockRowMut, Facts, HIGH_PASS_UNIT, INV_255, INV_4080, LUMA, SOFT_CLAMP, Stem, StemBlock,
    TILE_BLOCKS,
};
use super::super::gray::{TINT_BLOCK_LIMIT, TINT_PIXEL_MAX};
use super::{
    Columns, Q_STACK_CAP, QUANT_OFF_SAFE_MAX, QuantI16, QuantRefs, RowMoments, is_low_chroma_scalar,
};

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

/// The four rows of a 4x4 block as `rrrr gggg bbbb`, the last four bytes zero.
///
/// # Safety
///
/// Caller guarantees AVX2, and that `channels` is 3 or 4 and the block is
/// readable.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn block_rows(base: *const u8, row_bytes: usize, channels: usize) -> [__m128i; 4] {
    let by_channel = if channels == 3 {
        _mm_setr_epi8(0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11, -1, -1, -1, -1)
    } else {
        _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, -1, -1, -1, -1)
    };
    std::array::from_fn(|dy| {
        // SAFETY: the caller guarantees the block.
        let pixels = unsafe {
            let row = base.add(dy * row_bytes);
            // Four RGB pixels are 12 bytes, and the last ones of the page
            // have nothing readable after them.
            if channels == 3 {
                _mm_insert_epi32::<2>(
                    _mm_loadl_epi64(row.cast()),
                    row.add(8).cast::<i32>().read_unaligned(),
                )
            } else {
                _mm_loadu_si128(row.cast())
            }
        };
        _mm_shuffle_epi8(pixels, by_channel)
    })
}

/// Transpose [`block_rows`] into one vector per channel, with the block's
/// first pixel and whether all sixteen are the same.
#[inline]
#[target_feature(enable = "avx2")]
fn block_planes([p0, p1, p2, p3]: [__m128i; 4]) -> ([__m128i; 3], [u8; 3], bool) {
    let (rg0, rg1) = (_mm_unpacklo_epi32(p0, p1), _mm_unpacklo_epi32(p2, p3));
    let rv = _mm_unpacklo_epi64(rg0, rg1);
    let gv = _mm_unpackhi_epi64(rg0, rg1);
    let bv = _mm_unpacklo_epi64(_mm_unpackhi_epi32(p0, p1), _mm_unpackhi_epi32(p2, p3));
    let first = [rv, gv, bv].map(|v| _mm_cvtsi128_si32(v) as u8);
    let eq = _mm_and_si128(
        _mm_and_si128(
            _mm_cmpeq_epi8(rv, _mm_set1_epi8(first[0] as i8)),
            _mm_cmpeq_epi8(gv, _mm_set1_epi8(first[1] as i8)),
        ),
        _mm_cmpeq_epi8(bv, _mm_set1_epi8(first[2] as i8)),
    );
    ([rv, gv, bv], first, _mm_movemask_epi8(eq) == 0xffff)
}

/// The facts of a block that is not solid, and its smallest and largest green.
#[inline]
#[target_feature(enable = "avx2")]
fn block_facts([rv, gv, bv]: [__m128i; 3]) -> (Facts, u8, u8) {
    let zero = _mm_setzero_si128();
    // Row-major pixels to the 2x2 quarters `diff_stats` reads.
    let by_quarter = _mm_setr_epi8(0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15);
    let sums = [rv, gv, bv].map(|v| {
        let halves = _mm_sad_epu8(v, zero);
        let sum = _mm_add_epi32(halves, _mm_unpackhi_epi64(halves, halves));
        _mm_cvtsi128_si32(sum) as i16
    });
    let darkest = hmin_epu8(gv);
    let brightest = !hmin_epu8(_mm_xor_si128(gv, _mm_set1_epi8(-1)));
    let [r16, g16, b16] =
        [rv, gv, bv].map(|v| _mm256_cvtepu8_epi16(_mm_shuffle_epi8(v, by_quarter)));
    let stats = diff_stats([
        _mm256_sub_epi16(r16, g16),
        _mm256_sub_epi16(g16, b16),
        _mm256_sub_epi16(r16, b16),
    ]);
    let [max_d, min_d, quarter_mid] = stats.map(|v| first_three(v));
    let facts = Facts {
        small: [sums, max_d, min_d, quarter_mid],
        solid: None,
        green_range: brightest - darkest,
    };
    (facts, darkest, brightest)
}

/// Reduce a row of 4x4 blocks to their integer [`Facts`] only.
///
/// # Safety
///
/// Caller guarantees AVX2, that each block in `out` is inside `pixels` with row
/// width `width`, and that `channels` is 3 or 4.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn stem_ints_row(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
    out: &mut [Facts],
) {
    let row_bytes = width * channels;
    let start = y * row_bytes + x * channels;
    let mut before = [_mm_set1_epi8(-1); 4];
    let mut facts = Facts::default();
    for (col, out) in out.iter_mut().enumerate() {
        // SAFETY: the caller guarantees each block.
        let rows = unsafe {
            block_rows(
                pixels.as_ptr().add(start + col * 4 * channels),
                row_bytes,
                channels,
            )
        };
        let changed = std::array::from_fn::<_, 4, _>(|i| _mm_xor_si128(rows[i], before[i]))
            .into_iter()
            .fold(_mm_setzero_si128(), |a, b| _mm_or_si128(a, b));
        // Never equal to the first `before`: the last bytes of a row are zero.
        if _mm_testz_si128(changed, changed) == 0 {
            before = rows;
            let (planes, first, solid) = block_planes(rows);
            facts = if solid {
                Facts::solid(first)
            } else {
                block_facts(planes).0
            };
        }
        *out = facts;
    }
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
                let unit = _mm256_set1_ps(INV_255);
                // The last solid block, and a row of its pixels as loaded.
                let mut solid = StemBlock::default();
                let mut solid_row = zero;

                for col in 0..out.len() {
                    let rows = block_rows(row_base.add(col * 4 * channels), row_bytes, channels);
                    // Margins and flat fills run on, so try that first.
                    let changed = rows
                        .map(|row| _mm_xor_si128(row, solid_row))
                        .into_iter()
                        .fold(zero, |a, b| _mm_or_si128(a, b));
                    if _mm_testz_si128(changed, changed) == 1 && solid.facts.solid.is_some() {
                        out.set(col, &solid);
                        continue;
                    }
                    let ([rv, gv, bv], first, is_solid) = block_planes(rows);
                    if is_solid {
                        solid = StemBlock::solid(avx8_stem, struct_stem, first);
                        solid_row = rows[0];
                        out.set(col, &solid);
                        continue;
                    }

                    let (facts, darkest, brightest) = block_facts([rv, gv, bv]);
                    let [sums, max_d, min_d, _] = facts.small;

                    let a_eval =
                        |[r, g, b]: [__m256; 3]| mla(mla(mla(a_bv, r, a_wr), g, a_wg), b, a_wb);
                    let s_eval =
                        |[r, g, b]: [__m256; 3]| mla(mla(mla(s_bv, r, s_wr), g, s_wg), b, s_wb);
                    let a_mean = a_eval(sums.map(|sum| _mm256_set1_ps(f32::from(sum) * INV_4080)));
                    let finish = |a_max, a_abs_mean, s_max| {
                        let mut block = StemBlock {
                            facts,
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
        let [a, b, c, d]: [__m128i; 4] = std::array::from_fn(|i| _mm_shuffle_epi8(load(i), order));
        let (rg_lo, rg_hi) = (_mm_unpacklo_epi32(a, b), _mm_unpacklo_epi32(c, d));
        let (ba_lo, ba_hi) = (_mm_unpackhi_epi32(a, b), _mm_unpackhi_epi32(c, d));
        [
            _mm_unpacklo_epi64(rg_lo, rg_hi),
            _mm_unpackhi_epi64(rg_lo, rg_hi),
            _mm_unpacklo_epi64(ba_lo, ba_hi),
        ]
    }
}

/// The largest `max(r, g, b) - min(r, g, b)` over `rows` rows of `width`
/// pixels, and whether every pixel is the same as the first.
///
/// # Safety
///
/// Caller guarantees AVX2, that `channels` is 3 or 4, that `width` is a
/// multiple of 16 and that `rows` rows of `width` pixels, `row_bytes` apart,
/// are readable at `from`.
#[target_feature(enable = "avx2")]
pub(in crate::ogsox_v2) unsafe fn spread_and_solid(
    from: *const u8,
    row_bytes: usize,
    channels: usize,
    width: usize,
    rows: usize,
) -> (u8, bool) {
    // SAFETY: the caller guarantees every row.
    unsafe {
        let first: [__m128i; 3] = std::array::from_fn(|i| _mm_set1_epi8(*from.add(i) as i8));
        let zero = _mm_setzero_si128();
        let (mut spread, mut changed) = (zero, zero);
        for y in 0..rows {
            let row = from.add(y * row_bytes);
            for x in (0..width).step_by(16) {
                let [r, g, b] = planes_16(row.add(x * channels), channels);
                let high = _mm_max_epu8(_mm_max_epu8(r, g), b);
                let low = _mm_min_epu8(_mm_min_epu8(r, g), b);
                spread = _mm_max_epu8(spread, _mm_sub_epi8(high, low));
                for (plane, first) in [r, g, b].into_iter().zip(first) {
                    changed = _mm_or_si128(changed, _mm_xor_si128(plane, first));
                }
            }
        }
        let largest = !hmin_epu8(_mm_xor_si128(spread, _mm_set1_epi8(-1)));
        (largest, _mm_testz_si128(changed, changed) == 1)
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
                    over =
                        _mm256_or_si256(over, _mm256_cmpgt_epi16(_mm256_abs_epi16(offset), limit));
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
        /// With `RANGE` there is no bias, which leaves two registers for the
        /// smallest and largest output it then returns.
        ///
        /// # Safety
        ///
        /// Caller guarantees the required x86 features, `side >= 2`,
        /// `weight.len() == 9 * VECS * 8`, `bias.len() == VECS * 8`
        /// unless `RANGE`, and
        /// `top`, `mid`, `bot`, `out` all have length `side * VECS * 8`.
        #[target_feature(enable = $features)]
        pub(super) unsafe fn $name<const VECS: usize, const RANGE: bool>(
            [top, mid, bot]: [&[f32]; 3],
            side: usize,
            weight: &[f32],
            bias: &[f32],
            repeats: u64,
            out: &mut [f32],
        ) -> (f32, f32) {
            unsafe {
                let channels = VECS * 8;
                let zero = _mm256_setzero_ps();
                let mla = $mla;
                let mut bias_v = [zero; VECS];
                if !RANGE {
                    for (g, bv) in bias_v.iter_mut().enumerate() {
                        *bv = _mm256_loadu_ps(bias.as_ptr().add(g * 8));
                    }
                }
                let start = |bias, p, w| {
                    if RANGE {
                        _mm256_mul_ps(p, w)
                    } else {
                        mla(bias, p, w)
                    }
                };
                let mut low = _mm256_set1_ps(f32::INFINITY);
                let mut high = _mm256_set1_ps(f32::NEG_INFINITY);
                let mut store = |to: *mut f32, v: __m256| {
                    if RANGE {
                        low = _mm256_min_ps(low, v);
                        high = _mm256_max_ps(high, v);
                    }
                    _mm256_storeu_ps(to, v);
                };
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
                let mut pixel = |xs: [usize; 3], out_ptr: *mut f32| {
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
                        store(out_ptr.add(g * 8), a);
                    }
                };

                let right_edge = side - 1;
                pixel(reflect(0), row_out);
                pixel(reflect(right_edge), row_out.add(right_edge * channels));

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
                        let mut a0 = start(bv, p, w0);
                        let p = _mm256_loadu_ps(r0_base.add(base + channels));
                        a0 = mla(a0, p, w1);
                        let mut a1 = start(bv, p, w0);
                        let p = _mm256_loadu_ps(r0_base.add(base + 2 * channels));
                        a0 = mla(a0, p, w2);
                        a1 = mla(a1, p, w1);
                        let mut a2 = start(bv, p, w0);
                        let p = _mm256_loadu_ps(r0_base.add(base + 3 * channels));
                        a1 = mla(a1, p, w2);
                        a2 = mla(a2, p, w1);
                        let mut a3 = start(bv, p, w0);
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
                        store(op, a0);
                        store(op.add(channels), a1);
                        store(op.add(2 * channels), a2);
                        store(op.add(3 * channels), a3);
                        x += 4;
                    }
                    while x < right_edge {
                        if repeats >> x & 1 == 1 {
                            x += 1;
                            continue;
                        }
                        let base = (x - 1) * channels + off;
                        let mut a = start(bv, _mm256_loadu_ps(r0_base.add(base)), w0);
                        a = mla(a, _mm256_loadu_ps(r0_base.add(base + channels)), w1);
                        a = mla(a, _mm256_loadu_ps(r0_base.add(base + 2 * channels)), w2);
                        a = mla(a, _mm256_loadu_ps(r1_base.add(base)), w3);
                        a = mla(a, _mm256_loadu_ps(r1_base.add(base + channels)), w4);
                        a = mla(a, _mm256_loadu_ps(r1_base.add(base + 2 * channels)), w5);
                        a = mla(a, _mm256_loadu_ps(r2_base.add(base)), w6);
                        a = mla(a, _mm256_loadu_ps(r2_base.add(base + channels)), w7);
                        a = mla(a, _mm256_loadu_ps(r2_base.add(base + 2 * channels)), w8);
                        store(row_out.add(x * channels + off), a);
                        x += 1;
                    }
                }
                if !RANGE {
                    return (0.0, 0.0);
                }
                let mut lanes = [[0.0f32; 8]; 2];
                _mm256_storeu_ps(lanes[0].as_mut_ptr(), low);
                _mm256_storeu_ps(lanes[1].as_mut_ptr(), high);
                (
                    lanes[0].into_iter().fold(f32::INFINITY, f32::min),
                    lanes[1].into_iter().fold(f32::NEG_INFINITY, f32::max),
                )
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
) -> bool {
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
    true
}

/// Per-channel mean of the `K` largest values.
///
/// # Safety
///
/// Caller guarantees AVX2, `out.len()` a multiple of 8 and `data.len()` a
/// multiple of `out.len()`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn top_mean<const K: usize>(data: &[f32], out: &mut [f32]) {
    let channels = out.len();
    for (g, out) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let mut top = [_mm256_set1_ps(f32::NEG_INFINITY); K];
        for pixel in data.chunks_exact(channels) {
            // SAFETY: `g` is one of the pixel's groups of eight channels.
            let mut value = unsafe { _mm256_loadu_ps(pixel.as_ptr().add(g * 8)) };
            for rank in &mut top {
                let held = *rank;
                *rank = _mm256_max_ps(value, held);
                value = _mm256_min_ps(value, held);
            }
        }
        let sum = top[1..]
            .iter()
            .fold(top[0], |sum, &v| _mm256_add_ps(sum, v));
        let mean = _mm256_div_ps(sum, _mm256_set1_ps(K as f32));
        // SAFETY: `out` is as wide as the vector.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), mean) };
    }
}

/// Per-channel population standard deviation over `data` in ascending pixel order.
///
/// # Safety
///
/// Caller guarantees AVX2, `mean.len() == out.len() == VECS * 8`,
/// `data.len() > 0`, and `data.len()` is a multiple of `VECS * 8`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn deviation<const VECS: usize>(
    data: &[f32],
    mean: &[f32],
    out: &mut [f32],
) -> bool {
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
    true
}

/// Update per-channel `max` and running `sum` over one freshly-written row
/// while it is still hot in L1d, preserving ascending pixel order.
///
/// # Safety
///
/// Caller guarantees AVX2, `max.len() == sum.len() == VECS * 8`, and
/// `row.len()` is a multiple of `VECS * 8`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn max_sum_row<const VECS: usize>(row: &[f32], max: &mut [f32], sum: &mut [f32]) {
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

/// See [`super::struct_inputs_row`].
///
/// # Safety
///
/// Caller guarantees AVX2, and per block in `facts` one entry in `struct_max`,
/// three in `d` and `high_pass` and 29 in `out`, for at most 64 blocks.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn struct_inputs_row(
    facts: &[Facts],
    struct_max: &[[f32; 8]],
    d: &[i32],
    high_pass: &[i32],
    [i0, i1, i2]: [f32; 3],
    repeats: u64,
    out: &mut [f32],
) {
    let three = _mm_setr_epi32(-1, -1, -1, 0);
    let (sum, value) = (INV_4080, INV_255);
    let units = _mm256_setr_ps(sum, sum, sum, value, value, value, value, value);
    let inv_deviation = _mm_setr_ps(i0, i1, i2, 0.0);
    let limit = _mm_set1_ps(SOFT_CLAMP);
    let sign = _mm_set1_ps(-0.0);
    let mut columns = Columns::new(facts.len(), repeats);
    while let Some([x]) = columns.next::<1>() {
        let small = facts[x].small.as_flattened();
        // SAFETY: twelve values are readable, the mask keeps the other loads
        // inside their triple, and every store ends at or before the 29th
        // value and overwrites what the one before it had to spare.
        unsafe {
            let triple =
                |from: &[i32]| _mm_cvtepi32_ps(_mm_maskload_epi32(from.as_ptr().add(x * 3), three));
            let first = _mm256_cvtepi16_epi32(_mm_loadu_si128(small.as_ptr().cast()));
            let first = _mm256_mul_ps(_mm256_cvtepi32_ps(first), units);
            let last = _mm_cvtepi16_epi32(_mm_loadl_epi64(small.as_ptr().add(8).cast()));
            let last = _mm_mul_ps(_mm_cvtepi32_ps(last), _mm_set1_ps(value));

            let parts = _mm256_castps256_ps128(first);
            let parts = _mm_mul_ps(parts, _mm_setr_ps(LUMA[0], LUMA[1], LUMA[2], 0.0));
            let luma = _mm_add_ss(parts, _mm_shuffle_ps::<1>(parts, parts));
            let luma = _mm_add_ss(luma, _mm_shuffle_ps::<2>(parts, parts));

            let d = _mm_mul_ps(triple(d), _mm_set1_ps(sum));
            let ratio = _mm_mul_ps(d, inv_deviation);
            let clamped = _mm_div_ps(
                _mm_mul_ps(limit, ratio),
                _mm_add_ps(_mm_andnot_ps(sign, ratio), limit),
            );
            let distance = _mm_mul_ps(triple(high_pass), _mm_set1_ps(HIGH_PASS_UNIT));

            let out = out.as_mut_ptr().add(x * 29);
            _mm256_storeu_ps(out, first);
            _mm_storeu_ps(out.add(8), last);
            _mm_storeu_ps(out.add(12), _mm_mul_ps(d, _mm_shuffle_ps::<0>(luma, luma)));
            _mm_storeu_ps(out.add(15), distance);
            _mm_storeu_ps(out.add(18), clamped);
            _mm256_storeu_ps(out.add(21), _mm256_loadu_ps(struct_max[x].as_ptr()));
        }
    }
}

/// Smallest and largest value of a row.
#[inline]
#[target_feature(enable = "avx2")]
fn row_range(input: &[f32]) -> (f32, f32) {
    let (chunks, tail) = input.as_chunks::<32>();
    // Four of each, so that no step waits for the one before it.
    let mut lows = [_mm256_set1_ps(f32::INFINITY); 4];
    let mut highs = [_mm256_set1_ps(f32::NEG_INFINITY); 4];
    for chunk in chunks {
        for i in 0..4 {
            // SAFETY: `chunk` is 32 floats long.
            let v = unsafe { _mm256_loadu_ps(chunk.as_ptr().add(i * 8)) };
            lows[i] = _mm256_min_ps(lows[i], v);
            highs[i] = _mm256_max_ps(highs[i], v);
        }
    }
    let [a, b, c, d] = lows;
    let low = _mm256_min_ps(_mm256_min_ps(a, b), _mm256_min_ps(c, d));
    let [a, b, c, d] = highs;
    let high = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d));
    let mut lanes = [[0.0f32; 8]; 2];
    // SAFETY: each half of `lanes` is eight floats long.
    unsafe {
        _mm256_storeu_ps(lanes[0].as_mut_ptr(), low);
        _mm256_storeu_ps(lanes[1].as_mut_ptr(), high);
    }
    let low = lanes[0].iter().chain(tail).copied().reduce(f32::min);
    let high = lanes[1].iter().chain(tail).copied().reduce(f32::max);
    (low.unwrap_or(0.0), high.unwrap_or(0.0))
}

/// Quantize the columns of a row that are not in `repeats` to `u8` over the
/// row's range, or `bounds` if known, and return `(scale, minimum)`.  Returns
/// `None` when the range does not quantize.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn quantize_row_u8(
    input: &[f32],
    channels: usize,
    repeats: u64,
    bounds: Option<(f32, f32)>,
    out: &mut [MaybeUninit<u8>],
) -> Option<(f32, f32)> {
    let out = out.get_mut(..input.len())?;
    let (x_min, x_max) = bounds.unwrap_or_else(|| row_range(input));
    let range = x_max - x_min;
    let (scale, inv) = (range * (1.0 / 255.0), 255.0 / range);
    let off = (-f64::from(x_min) * f64::from(inv)) as f32;
    if !range.is_finite()
        || range <= 0.0
        || !inv.is_finite()
        || scale <= 0.0
        || !off.is_finite()
        || off.abs() >= QUANT_OFF_SAFE_MAX
    {
        return None;
    }
    let mut fresh = Columns::new(input.len() / channels, repeats).0;
    while fresh != 0 {
        let from = fresh.trailing_zeros() as usize;
        let run = (!(fresh >> from)).trailing_zeros() as usize;
        let run = from * channels..(from + run) * channels;
        quantize_u8(&input[run.clone()], inv, off, &mut out[run]);
        // Carries through the run and clears it.
        fresh &= fresh.wrapping_add(1 << from);
    }
    Some((scale, x_min))
}

/// `input * inv + off` as `u8`, for a multiple of eight values.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn quantize_u8(input: &[f32], inv: f32, off: f32, out: &mut [MaybeUninit<u8>]) {
    let (inv, off) = (_mm256_set1_ps(inv), _mm256_set1_ps(off));
    // The packs work within 128-bit lanes; this puts their dwords in order.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let (chunks, tail) = input.as_chunks::<32>();
    let (out_chunks, out_tail) = out.as_chunks_mut::<32>();
    for (chunk, out) in chunks.iter().zip(out_chunks) {
        // SAFETY: `chunk` is 32 floats long and `out` 32 bytes.
        unsafe {
            let [a, b, c, d]: [__m256i; 4] = std::array::from_fn(|i| {
                let v = _mm256_loadu_ps(chunk.as_ptr().add(i * 8));
                _mm256_cvtps_epi32(_mm256_fmadd_ps(v, inv, off))
            });
            let packed = _mm256_packus_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
            let packed = _mm256_permutevar8x32_epi32(packed, order);
            _mm256_storeu_si256(out.as_mut_ptr().cast(), packed);
        }
    }
    for (chunk, out) in tail
        .as_chunks::<8>()
        .0
        .iter()
        .zip(out_tail.as_chunks_mut::<8>().0)
    {
        // SAFETY: `chunk` is eight floats long and `out` eight bytes.
        unsafe {
            let v = _mm256_loadu_ps(chunk.as_ptr());
            let q = _mm256_cvtps_epi32(_mm256_fmadd_ps(v, inv, off));
            let q = _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
            _mm_storel_epi64(out.as_mut_ptr().cast(), _mm_packus_epi16(q, q));
        }
    }
}

macro_rules! define_conv_relu_u8i8 {
    ($name:ident, $features:literal, $dot:expr) => {
        /// `relu(bias + quant(input) * weight)` over one row for `IN4 * 4`
        /// inputs and `OUT_VECS * 8` outputs, and with `RESIDUAL`
        /// `skip + scale * relu(..)`.
        ///
        /// Returns `false`, with `out` untouched, when the row does not
        /// quantize.
        ///
        /// # Safety
        ///
        /// Caller guarantees the required x86 features, `quant` packed for
        /// these shapes, `bias.len() == OUT_VECS * 8`, `input` and `out` of
        /// the same number of pixels, and if `RESIDUAL`, `skip.len() ==
        /// out.len()` and `scale.len() == bias.len()`.
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = $features)]
        pub(super) unsafe fn $name<
            const IN4: usize,
            const OUT_VECS: usize,
            const PIXELS: usize,
            const RESIDUAL: bool,
        >(
            input: &[f32],
            bias: &[f32],
            [skip, scale]: [&[f32]; 2],
            repeats: u64,
            quant: QuantRefs<'_>,
            bounds: Option<(f32, f32)>,
            out: &mut [f32],
        ) -> bool {
            let (inputs, outputs) = (IN4 * 4, OUT_VECS * 8);
            let mut row = [MaybeUninit::<u8>::uninit(); Q_STACK_CAP];
            let Some((x_scale, x_min)) = quantize_row_u8(input, inputs, repeats, bounds, &mut row)
            else {
                return false;
            };
            let dot = $dot;
            unsafe {
                let load = |from: &[f32], g: usize| _mm256_loadu_ps(from.as_ptr().add(g * 8));
                let x_scale = _mm256_set1_ps(x_scale);
                let x_min = _mm256_set1_ps(x_min);
                let sum_scale: [__m256; OUT_VECS] =
                    std::array::from_fn(|g| _mm256_mul_ps(x_scale, load(quant.w_scale, g)));
                let sum_bias: [__m256; OUT_VECS] = std::array::from_fn(|g| {
                    _mm256_fmadd_ps(x_min, load(quant.w_col_sum_scaled, g), load(bias, g))
                });
                let zero = _mm256_setzero_ps();
                let row = row.as_ptr().cast::<u8>();
                let weight = quant.w_packed.as_ptr();
                let mut columns = Columns::new(out.len() / outputs, repeats);
                while let Some(at) = columns.next::<PIXELS>() {
                    let mut acc = [[_mm256_setzero_si256(); OUT_VECS]; PIXELS];
                    for k in 0..IN4 {
                        let w = weight.add(k * 4 * outputs);
                        for (&at, acc) in at.iter().zip(&mut acc) {
                            let four = row.add(at * inputs + k * 4).cast::<i32>();
                            let x = _mm256_set1_epi32(four.read_unaligned());
                            for (g, acc) in acc.iter_mut().enumerate() {
                                *acc = dot(*acc, x, _mm256_loadu_si256(w.add(g * 32).cast()));
                            }
                        }
                    }
                    for (at, acc) in at.into_iter().zip(acc) {
                        for (g, acc) in acc.into_iter().enumerate() {
                            let sum =
                                _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), sum_scale[g], sum_bias[g]);
                            let mut result = _mm256_max_ps(sum, zero);
                            let at = at * outputs + g * 8;
                            if RESIDUAL {
                                let skip = _mm256_loadu_ps(skip.as_ptr().add(at));
                                result = _mm256_fmadd_ps(load(scale, g), result, skip);
                            }
                            _mm256_storeu_ps(out.as_mut_ptr().add(at), result);
                        }
                    }
                }
            }
            true
        }
    };
}

// `QuantI8` bounds each pair of weights so that `vpmaddubsw` cannot saturate,
// which makes this exact: the same integers as `vpdpbusd` in three steps.
define_conv_relu_u8i8!(conv_relu_u8i8, "avx2,fma", |acc, x, w| {
    let pairs = _mm256_maddubs_epi16(x, w);
    _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
});
define_conv_relu_u8i8!(
    conv_relu_u8i8_vnni,
    "avx2,fma,avx512vnni,avx512vl",
    |acc, x, w| _mm256_dpbusd_epi32(acc, x, w)
);

macro_rules! define_conv_relu_i16_prequant {
    ($name:ident, $features:literal, $dot:expr) => {
        /// `relu(bias + q_in * weight)` over one row of `INPUTS` fixed-point
        /// values and `OUT_VECS * 8` outputs per pixel.
        ///
        /// # Safety
        ///
        /// Caller guarantees the required x86 features, `quant` packed for
        /// these shapes, `bias.len() == OUT_VECS * 8`, and `q_in` and `out` of
        /// the same number of pixels.
        #[target_feature(enable = $features)]
        pub(super) unsafe fn $name<
            const INPUTS: usize,
            const OUT_VECS: usize,
            const PIXELS: usize,
        >(
            q_in: &[i16],
            bias: &[f32],
            repeats: u64,
            quant: &QuantI16,
            out: &mut [f32],
        ) {
            let outputs = OUT_VECS * 8;
            let dot = $dot;
            unsafe {
                let zero = _mm256_setzero_ps();
                let weight = quant.w_pairs.as_ptr();
                let mut columns = Columns::new(out.len() / outputs, repeats);
                while let Some(at) = columns.next::<PIXELS>() {
                    let mut acc = [[_mm256_setzero_si256(); OUT_VECS]; PIXELS];
                    for k in 0..INPUTS.div_ceil(2) {
                        let w = weight.add(k * 2 * outputs);
                        for (&at, acc) in at.iter().zip(&mut acc) {
                            let from = q_in.as_ptr().add(at * INPUTS + k * 2);
                            // An odd last input has no partner to read.
                            let two = if k * 2 + 1 < INPUTS {
                                from.cast::<i32>().read_unaligned()
                            } else {
                                i32::from(*from as u16)
                            };
                            let x = _mm256_set1_epi32(two);
                            for (g, acc) in acc.iter_mut().enumerate() {
                                *acc = dot(*acc, x, _mm256_loadu_si256(w.add(g * 16).cast()));
                            }
                        }
                    }
                    for (at, acc) in at.into_iter().zip(acc) {
                        for (g, acc) in acc.into_iter().enumerate() {
                            let sum = _mm256_fmadd_ps(
                                _mm256_cvtepi32_ps(acc),
                                _mm256_loadu_ps(quant.w_scale.as_ptr().add(g * 8)),
                                _mm256_loadu_ps(bias.as_ptr().add(g * 8)),
                            );
                            _mm256_storeu_ps(
                                out.as_mut_ptr().add(at * outputs + g * 8),
                                _mm256_max_ps(sum, zero),
                            );
                        }
                    }
                }
            }
        }
    };
}

define_conv_relu_i16_prequant!(conv_relu_i16_prequant, "avx2,fma", |acc, x, w| {
    _mm256_add_epi32(acc, _mm256_madd_epi16(x, w))
});
define_conv_relu_i16_prequant!(
    conv_relu_i16_prequant_vnni,
    "avx2,fma,avx512vnni,avx512vl",
    |acc, x, w| _mm256_dpwssd_epi32(acc, x, w)
);

/// Add every `size` pixels of `row` to one pixel of `out`, in order.
///
/// # Safety
///
/// Caller guarantees AVX2, and that `out` holds one pixel of `VECS * 8`
/// channels for every `size` whole pixels of `row`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn pool_row<const VECS: usize>(row: &[f32], size: usize, out: &mut [f32]) {
    let channels = VECS * 8;
    for (out, pixels) in out
        .chunks_exact_mut(channels)
        .zip(row.chunks_exact(size * channels))
    {
        // SAFETY: every pixel is `VECS * 8` floats long.
        unsafe {
            let load = |from: &[f32], g: usize| _mm256_loadu_ps(from.as_ptr().add(g * 8));
            let mut sums: [__m256; VECS] = std::array::from_fn(|g| load(out, g));
            for pixel in pixels.chunks_exact(channels) {
                for (g, sum) in sums.iter_mut().enumerate() {
                    *sum = _mm256_add_ps(*sum, load(pixel, g));
                }
            }
            for (g, sum) in sums.into_iter().enumerate() {
                _mm256_storeu_ps(out.as_mut_ptr().add(g * 8), sum);
            }
        }
    }
}

/// `(r, g, r, ..)` minus `(g, b, b, ..)` of the pixel sums in the low lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn channel_differences(rgb: __m128i) -> __m128i {
    let of = _mm_setr_epi8(0, 1, 2, 3, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let from = _mm_setr_epi8(2, 3, 4, 5, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    _mm_sub_epi16(_mm_shuffle_epi8(rgb, of), _mm_shuffle_epi8(rgb, from))
}

/// The first and the last eight of the twelve values in `facts.small`.
#[inline]
#[target_feature(enable = "avx2")]
fn small_values(facts: &Facts) -> [__m128i; 2] {
    let small = facts.small.as_flattened();
    // SAFETY: twelve values are readable.
    [0, 4].map(|at| unsafe { _mm_loadu_si128(small.as_ptr().add(at).cast()) })
}

/// See [`RowMoments`].
#[target_feature(enable = "avx2")]
pub(super) fn moments_row(facts: &[Facts; TILE_BLOCKS]) -> RowMoments {
    let mut sums = _mm256_setzero_si256();
    let mut squares = _mm256_setzero_si256();
    // 64 ranges of at most 510 fit in `i16`.
    let mut ranges = _mm_setzero_si128();
    let mut largest = [_mm_setzero_si128(); 2];
    let mut repeats = 0u64;
    let mut before = [_mm_setzero_si128(); 2];
    let mut green_range = 0;
    for (x, facts) in facts.iter().enumerate() {
        let small = small_values(facts);
        let [low, high] = small;
        // `(r, g, b)`, then their differences.
        let differences = _mm_slli_si128::<6>(channel_differences(low));
        let values = _mm_blend_epi16::<0b111>(differences, low);
        sums = _mm256_add_epi32(sums, _mm256_cvtepi16_epi32(values));
        // Zero upper halves, so `madd` squares one value per lane.
        let sizes = _mm256_cvtepu16_epi32(_mm_abs_epi16(values));
        squares = _mm256_add_epi32(squares, _mm256_madd_epi16(sizes, sizes));
        let range = _mm_sub_epi16(_mm_srli_si128::<6>(low), _mm_srli_si128::<4>(high));
        ranges = _mm_add_epi16(ranges, range);
        for (largest, values) in largest.iter_mut().zip(small) {
            *largest = _mm_max_epi16(*largest, _mm_abs_epi16(values));
        }
        // Whether a block is solid, and its colour, follows from the rest.
        let changed = _mm_or_si128(
            _mm_xor_si128(low, before[0]),
            _mm_xor_si128(high, before[1]),
        );
        let same = _mm_testz_si128(changed, changed) == 1 && facts.green_range == green_range;
        repeats |= u64::from(same) << x;
        (before, green_range) = (small, facts.green_range);
    }
    let mut lanes = [[0i32; 8]; 2];
    let mut range_lanes = [0i16; 8];
    let mut largest_lanes = [[0i16; 8]; 2];
    // SAFETY: every destination is as wide as its vector.
    unsafe {
        _mm256_storeu_si256(lanes[0].as_mut_ptr().cast(), sums);
        _mm256_storeu_si256(lanes[1].as_mut_ptr().cast(), squares);
        _mm_storeu_si128(range_lanes.as_mut_ptr().cast(), ranges);
        for (lanes, largest) in largest_lanes.iter_mut().zip(largest) {
            _mm_storeu_si128(lanes.as_mut_ptr().cast(), largest);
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

/// One row of the separable integer high-pass distance over 64 blocks.
///
/// `above`, `here` and `below` are padded by one triple on each side, and
/// `inside` is the size of a neighbourhood away from the left and right edge.
#[target_feature(enable = "avx2")]
pub(super) fn high_pass_row(
    above: &[i32],
    here: &[i32],
    below: &[i32],
    inside: i32,
    out: &mut [i32],
) {
    const OUT: usize = TILE_BLOCKS * 3;
    const PADDED: usize = OUT + 6;
    assert!([above, here, below].iter().all(|row| row.len() == PADDED));
    assert_eq!(out.len(), OUT);
    let mut column = [0i32; PADDED];
    for (((sum, above), here), below) in column.iter_mut().zip(above).zip(here).zip(below) {
        *sum = above + here + below;
    }
    let (count, factor) = (_mm256_set1_epi32(inside), _mm256_set1_epi32(36 / inside));
    for (i, out) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        // SAFETY: the last load ends at `OUT + 6`, the padded length.
        unsafe {
            let load =
                |from: &[i32], at: usize| _mm256_loadu_si256(from.as_ptr().add(i * 8 + at).cast());
            let sum = _mm256_add_epi32(load(&column, 0), load(&column, 3));
            let sum = _mm256_add_epi32(sum, load(&column, 6));
            let distance = _mm256_sub_epi32(_mm256_mullo_epi32(count, load(here, 3)), sum);
            let distance = _mm256_mullo_epi32(_mm256_abs_epi32(distance), factor);
            _mm256_storeu_si256(out.as_mut_ptr().cast(), distance);
        }
    }
    // The first and last block have a third fewer neighbours.
    let count = inside / 3 * 2;
    for i in [0, 1, 2, OUT - 3, OUT - 2, OUT - 1] {
        let sum = column[i] + column[i + 3] + column[i + 6];
        out[i] = (count * here[i + 3] - sum).abs() * (36 / count);
    }
}

/// `e^x` with a relative error below 4e-7, for `x` clamped to `-87.3..=88`.
/// No fused multiply-add, so the `fma` feature does not change the answer.
#[inline]
#[target_feature(enable = "avx2")]
fn exp(x: __m256) -> __m256 {
    let x = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-87.3)),
        _mm256_set1_ps(88.0),
    );
    let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    // ln 2 in two parts, of which `k` times the first is exact.
    let r = _mm256_sub_ps(x, _mm256_mul_ps(k, _mm256_set1_ps(0.693_145_75)));
    let r = _mm256_sub_ps(r, _mm256_mul_ps(k, _mm256_set1_ps(1.428_606_8e-6)));
    let mut p = _mm256_set1_ps(1.0 / 720.0);
    for factor in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(factor));
    }
    let bits = _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127));
    _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(bits)))
}

/// See [`super::silu_in_place`].
#[target_feature(enable = "avx2")]
pub(super) fn silu_in_place(values: &mut [[f32; 8]]) {
    let sign = _mm256_set1_ps(-0.0);
    for values in values {
        // SAFETY: `values` is as wide as the vector.
        unsafe {
            let x = _mm256_loadu_ps(values.as_ptr());
            let below = _mm256_add_ps(_mm256_set1_ps(1.0), exp(_mm256_xor_ps(x, sign)));
            _mm256_storeu_ps(values.as_mut_ptr(), _mm256_div_ps(x, below));
        }
    }
}

/// See [`super::add_exp_row`].
#[target_feature(enable = "avx2")]
pub(super) fn add_exp_row(row: &[f32], alpha: &[f32], extreme: &[f32], sum: &mut [f32]) {
    let add = |row: &[f32; 8], alpha: &[f32; 8], extreme: &[f32; 8], sum: &mut [f32; 8]| {
        // SAFETY: every array is as wide as the vector.
        unsafe {
            let load = |from: &[f32; 8]| _mm256_loadu_ps(from.as_ptr());
            let distance = _mm256_sub_ps(load(row), load(extreme));
            let power = exp(_mm256_mul_ps(load(alpha), distance));
            _mm256_storeu_ps(sum.as_mut_ptr(), _mm256_add_ps(load(sum), power));
        }
    };
    let (row, row_end) = row.as_chunks::<8>();
    let (alpha, alpha_end) = alpha.as_chunks::<8>();
    let (extreme, extreme_end) = extreme.as_chunks::<8>();
    let (sum, sum_end) = sum.as_chunks_mut::<8>();
    for (((row, alpha), extreme), sum) in row.iter().zip(alpha).zip(extreme).zip(sum) {
        add(row, alpha, extreme, sum);
    }
    let pad = |end: &[f32]| std::array::from_fn(|i| end.get(i).copied().unwrap_or(0.0));
    let mut last = pad(sum_end);
    add(&pad(row_end), &pad(alpha_end), &pad(extreme_end), &mut last);
    sum_end.copy_from_slice(&last[..sum_end.len()]);
}
