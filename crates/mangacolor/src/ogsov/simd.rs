//! The OGSOV pixel scan: NEON on aarch64, AVX2 or AVX-512 on x86-64, portable
//! scalar elsewhere.
//!
//! The scalar loop is the reference shape, and it is measured: forming
//! `4*(R-G)^2 + (R+G-2B)^2` and counting it into the histogram is one random
//! memory access per pixel, and a vector form of it was measured *slower* than
//! the scalar one.  The counts have to come back out of the vector registers
//! one at a time before they can be scattered, and that round trip costs more
//! than the arithmetic it saves.
//!
//! What the vector kernels do instead is answer the mask test sixteen (NEON),
//! thirty-two (AVX2) or sixty-four (AVX-512) pixels at a time.  A pixel whose
//! channels are closer together than the table's own
//! `min_spread` cannot be a hit, so a group where no pixel passes that test —
//! which is what a near-gray manga page produces, pixel after pixel — skips the
//! per-pixel maximum, minimum and table probe entirely.
//!
//! A group whose pixels all land in one bin, which on a near-gray page is
//! most of them, is counted with one add instead of a chain of increments of
//! the same counter.
//!
//! Both forms produce the same answer: the histogram holds integer counts, so
//! the order pixels are counted in cannot change a bin, and the hit count is
//! only ever read through `min(hits, 1024)`.

use crate::lookup::LookupTable;
use crate::rgb::RgbView;

/// One frame's distances and lookup hits.
///
/// The histogram is indexed by [`super::distance_squared`], whose largest value
/// is [`super::MAX_D2`] — the last bin — and that bound is asserted by a test.
///
/// `hits` is the count carried in from frame rows scanned before these.
pub(super) fn scan(
    rgb: &RgbView<'_>,
    histogram: &mut [u32],
    lookup: &LookupTable,
    threshold: u16,
    mut hits: u32,
) -> u32 {
    let height = rgb.height();
    for y in 0..height {
        let reds = rgb.red.row(y);
        let greens = rgb.green.row(y);
        let blues = rgb.blue.row(y);
        // SAFETY: NEON is part of the aarch64 baseline, the x86 module detects
        // what its kernels need, and they read only the rows they are handed.
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        unsafe {
            hits = vector::row(reds, greens, blues, histogram, lookup, threshold, hits);
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            hits = scalar::row(reds, greens, blues, histogram, lookup, threshold, hits);
        }
    }
    hits
}

/// The portable scan, which is the measured reference shape.
///
/// Where a vector kernel is compiled in it runs instead and this is kept as the
/// definition it has to match, which is why it may be unused.
#[cfg_attr(any(target_arch = "aarch64", target_arch = "x86_64"), allow(dead_code))]
mod scalar {
    use super::super::{MASK_HIT_CAP, distance_squared};
    use crate::lookup::LookupTable;

    /// Count one row, continuing from the hits counted so far.
    pub(super) fn row(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        histogram: &mut [u32],
        lookup: &LookupTable,
        threshold: u16,
        mut hits: u32,
    ) -> u32 {
        let min_spread = threshold as i32;
        for index in 0..reds.len() {
            let (red, green, blue) = (reds[index], greens[index], blues[index]);
            histogram[distance_squared(red, green, blue)] += 1;
            if hits < MASK_HIT_CAP {
                let high = red.max(green).max(blue) as i32;
                let low = red.min(green).min(blue) as i32;
                if high - low >= min_spread && lookup.contains(blue, green, red) {
                    hits += 1;
                }
            }
        }
        hits
    }
}

/// The aarch64 scan.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::super::{MASK_HIT_CAP, distance_squared};
    use crate::lookup::LookupTable;

    /// How many pixels one mask test covers.
    const WIDE: usize = 16;

    /// One bit per byte of a compare result: bit `4 * i + 3` is set when byte
    /// `i` is set, which is NEON's stand-in for `movemask`.
    ///
    /// SAFETY: NEON is part of the aarch64 baseline.
    #[inline]
    pub(super) unsafe fn candidates(mask: uint8x16_t) -> u64 {
        unsafe {
            let nibbles = vshrn_n_u16::<4>(vreinterpretq_u16_u8(mask));
            vget_lane_u64::<0>(vreinterpret_u64_u8(nibbles)) & 0x8888_8888_8888_8888
        }
    }

    /// Count sixteen pixels into the histogram.
    ///
    /// Near-gray pages put most groups in one bin, mostly zero; such a group
    /// is one add of sixteen instead of sixteen dependent increments of the
    /// same counter.
    ///
    /// SAFETY: the histogram holds one bin per possible distance.
    #[inline]
    unsafe fn count16(red: uint8x16_t, green: uint8x16_t, blue: uint8x16_t, histogram: *mut u32) {
        unsafe {
            // `4*(R-G)^2 + (R+G-2B)^2` with sixteen-bit intermediates: both
            // terms fit, and the sum is formed as a widening multiply-add.
            let twice_dx = |r: uint8x8_t, g: uint8x8_t| {
                vshlq_n_s16::<1>(vreinterpretq_s16_u16(vsubl_u8(r, g)))
            };
            let yb = |r: uint8x8_t, g: uint8x8_t, b: uint8x8_t| {
                vreinterpretq_s16_u16(vsubq_u16(vaddl_u8(r, g), vshll_n_u8::<1>(b)))
            };
            let squares = |dx: int16x8_t, yb: int16x8_t| {
                let low = vmull_s16(vget_low_s16(dx), vget_low_s16(dx));
                let high = vmull_high_s16(dx, dx);
                (
                    vmlal_s16(low, vget_low_s16(yb), vget_low_s16(yb)),
                    vmlal_high_s16(high, yb, yb),
                )
            };
            let (r0, g0, b0) = (vget_low_u8(red), vget_low_u8(green), vget_low_u8(blue));
            let (r1, g1, b1) = (vget_high_u8(red), vget_high_u8(green), vget_high_u8(blue));
            let (d0, d1) = squares(twice_dx(r0, g0), yb(r0, g0, b0));
            let (d2, d3) = squares(twice_dx(r1, g1), yb(r1, g1, b1));
            let first = vdupq_laneq_s32::<0>(d0);
            let same = vandq_u32(
                vandq_u32(vceqq_s32(d0, first), vceqq_s32(d1, first)),
                vandq_u32(vceqq_s32(d2, first), vceqq_s32(d3, first)),
            );
            if vminvq_u32(same) == u32::MAX {
                *histogram.add(vgetq_lane_s32::<0>(d0) as usize) += 16;
                return;
            }
            let mut distances = [0i32; 16];
            vst1q_s32(distances.as_mut_ptr(), d0);
            vst1q_s32(distances.as_mut_ptr().add(4), d1);
            vst1q_s32(distances.as_mut_ptr().add(8), d2);
            vst1q_s32(distances.as_mut_ptr().add(12), d3);
            for distance in distances {
                *histogram.add(distance as usize) += 1;
            }
        }
    }

    /// Count one row, continuing from the hits counted so far.
    ///
    /// SAFETY: the three slices are the same length, and the histogram holds
    /// one bin per possible distance.
    pub(super) unsafe fn row(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        histogram: &mut [u32],
        lookup: &LookupTable,
        threshold: u16,
        mut hits: u32,
    ) -> u32 {
        unsafe {
            let count = reds.len();
            // 256 means "nothing can hit"; narrowing that to `u8` would wrap
            // to zero and make every pixel a candidate.
            let min_spread = vdupq_n_u8(threshold.min(255) as u8);
            let min_spread_wide = threshold as i32;
            let mut index = 0usize;
            while index + WIDE <= count {
                let red = vld1q_u8(reds.as_ptr().add(index));
                let green = vld1q_u8(greens.as_ptr().add(index));
                let blue = vld1q_u8(blues.as_ptr().add(index));
                // SAFETY: the largest distance is `MAX_D2`, the last bin.
                count16(red, green, blue, histogram.as_mut_ptr());
                if hits < MASK_HIT_CAP {
                    let spread = vsubq_u8(
                        vmaxq_u8(vmaxq_u8(red, green), blue),
                        vminq_u8(vminq_u8(red, green), blue),
                    );
                    // Only the candidates are looked at, one set bit each; the
                    // spread test is already answered for them.
                    let mut bits = candidates(vcgeq_u8(spread, min_spread));
                    while bits != 0 {
                        let offset = index + (bits.trailing_zeros() / 4) as usize;
                        bits &= bits - 1;
                        if lookup.contains(blues[offset], greens[offset], reds[offset]) {
                            hits += 1;
                        }
                    }
                    hits = hits.min(MASK_HIT_CAP);
                }
                index += WIDE;
            }
            // The remainder is shorter than one group, so it goes one pixel at a
            // time.
            while index < count {
                let (red, green, blue) = (reds[index], greens[index], blues[index]);
                // SAFETY: as above.
                *histogram.get_unchecked_mut(distance_squared(red, green, blue)) += 1;
                if hits < MASK_HIT_CAP {
                    let high = red.max(green).max(blue) as i32;
                    let low = red.min(green).min(blue) as i32;
                    if high - low >= min_spread_wide && lookup.contains(blue, green, red) {
                        hits += 1;
                    }
                }
                index += 1;
            }
            hits
        }
    }
}

#[cfg(target_arch = "aarch64")]
use neon as vector;
#[cfg(target_arch = "x86_64")]
use x86 as vector;

/// The x86-64 scan, selected at run time.
///
/// The distances are formed in vector registers and counted as in
/// [`count32`].  The mask test runs thirty-two pixels at a time with a byte
/// compare and `movemask` on AVX2, sixty-four at a time into a mask register
/// on AVX-512, and its candidates are probed with gathers.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::super::{MASK_HIT_CAP, distance_squared};
    use crate::lookup::LookupTable;

    /// The candidates in one group: bit `i` is set when pixel `index + i` has a
    /// channel spread of at least `min_spread`.
    ///
    /// SAFETY: AVX2, and thirty-two bytes readable at `index` in every slice.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn candidates_avx2(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        index: usize,
        min_spread: __m256i,
    ) -> u64 {
        unsafe {
            let red = _mm256_loadu_si256(reds.as_ptr().add(index) as *const __m256i);
            let green = _mm256_loadu_si256(greens.as_ptr().add(index) as *const __m256i);
            let blue = _mm256_loadu_si256(blues.as_ptr().add(index) as *const __m256i);
            let spread = _mm256_sub_epi8(
                _mm256_max_epu8(_mm256_max_epu8(red, green), blue),
                _mm256_min_epu8(_mm256_min_epu8(red, green), blue),
            );
            // `spread >= min_spread`, as an unsigned byte compare.
            let mask = _mm256_cmpeq_epi8(_mm256_max_epu8(spread, min_spread), spread);
            _mm256_movemask_epi8(mask) as u32 as u64
        }
    }

    /// As above, sixty-four pixels into a mask register.
    ///
    /// SAFETY: AVX-512BW, and sixty-four bytes readable at `index` in every slice.
    #[inline]
    #[target_feature(enable = "avx512bw")]
    unsafe fn candidates_avx512(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        index: usize,
        min_spread: __m512i,
    ) -> u64 {
        unsafe {
            let red = _mm512_loadu_si512(reds.as_ptr().add(index) as *const _);
            let green = _mm512_loadu_si512(greens.as_ptr().add(index) as *const _);
            let blue = _mm512_loadu_si512(blues.as_ptr().add(index) as *const _);
            let spread = _mm512_sub_epi8(
                _mm512_max_epu8(_mm512_max_epu8(red, green), blue),
                _mm512_min_epu8(_mm512_min_epu8(red, green), blue),
            );
            _mm512_cmpge_epu8_mask(spread, min_spread)
        }
    }

    /// Count thirty-two pixels into the histogram.
    ///
    /// The distances are formed in vector registers: `4*(R-G)^2 + (R+G-2B)^2` is
    /// `(2(R-G))^2 + (R+G-2B)^2`, and both terms fit in an `i16`, so one
    /// `_mm256_madd_epi16` over the interleaved pair gives the sum of both
    /// squares as an exact `i32`.
    ///
    /// A group of exactly gray pixels -- a white, black or flat gray area,
    /// which is most of a manga page -- is all bin 0 and is added with one
    /// store.  Any other group is counted a run of equal distances at a time,
    /// instead of thirty-two read-modify-writes to mostly the same word, which
    /// would each wait for the one before.
    ///
    /// The first `skip` pixels are not counted: a row's last group overlaps
    /// the one before it rather than going a pixel at a time.
    ///
    /// SAFETY: AVX2, thirty-two bytes readable at each pointer, `skip < 32`,
    /// and the histogram holds one bin per possible distance.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn count32(
        reds: *const u8,
        greens: *const u8,
        blues: *const u8,
        histogram: *mut u32,
        skip: u32,
    ) {
        unsafe {
            let zero = _mm256_setzero_si256();
            let red = _mm256_loadu_si256(reds as *const __m256i);
            let green = _mm256_loadu_si256(greens as *const __m256i);
            let blue = _mm256_loadu_si256(blues as *const __m256i);
            // Exactly gray pixels are distance 0, and on a scanned page most
            // groups are all gray: the byte compare answers them before any
            // widening.
            let gray = _mm256_and_si256(
                _mm256_cmpeq_epi8(red, green),
                _mm256_cmpeq_epi8(green, blue),
            );
            if _mm256_movemask_epi8(gray) == -1 {
                *histogram += 32 - skip;
                return;
            }

            #[inline]
            #[target_feature(enable = "avx2")]
            unsafe fn squares(red: __m256i, green: __m256i, blue: __m256i) -> (__m256i, __m256i) {
                let twice_dx = _mm256_slli_epi16::<1>(_mm256_sub_epi16(red, green));
                let yb =
                    _mm256_sub_epi16(_mm256_add_epi16(red, green), _mm256_slli_epi16::<1>(blue));
                let low = _mm256_unpacklo_epi16(twice_dx, yb);
                let high = _mm256_unpackhi_epi16(twice_dx, yb);
                (_mm256_madd_epi16(low, low), _mm256_madd_epi16(high, high))
            }

            let (d0, d1) = squares(
                _mm256_unpacklo_epi8(red, zero),
                _mm256_unpacklo_epi8(green, zero),
                _mm256_unpacklo_epi8(blue, zero),
            );
            let (d2, d3) = squares(
                _mm256_unpackhi_epi8(red, zero),
                _mm256_unpackhi_epi8(green, zero),
                _mm256_unpackhi_epi8(blue, zero),
            );

            // The unpacks left pixels `0..4, 16..20` in `d0`, `4..8, 20..24` in
            // `d1`, and the next eight of each in `d2` and `d3`; their halves
            // recombined are the group in pixel order.
            let ordered = [
                _mm256_permute2x128_si256::<0x20>(d0, d1),
                _mm256_permute2x128_si256::<0x20>(d2, d3),
                _mm256_permute2x128_si256::<0x31>(d0, d1),
                _mm256_permute2x128_si256::<0x31>(d2, d3),
            ];
            // Neighbouring pixels of a scanned page mostly share a distance:
            // a pixel starts a run where it differs from the one before it,
            // and each run is one add of its length.  The adds do not wait on
            // each other the way repeated increments of one counter do.
            let rotate = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
            let mut same = 0u32;
            let mut before = ordered[0];
            for (part, &distances) in ordered.iter().enumerate() {
                let previous = _mm256_blend_epi32::<1>(
                    _mm256_permutevar8x32_epi32(distances, rotate),
                    _mm256_permutevar8x32_epi32(before, rotate),
                );
                let equal = _mm256_cmpeq_epi32(distances, previous);
                same |= (_mm256_movemask_ps(_mm256_castsi256_ps(equal)) as u32) << (part * 8);
                before = distances;
            }
            // The first counted pixel always starts a run.
            let mut starts = (!same | 1 << skip) & u32::MAX << skip;
            let mut distances = [0i32; 32];
            for (part, &ordered) in ordered.iter().enumerate() {
                _mm256_storeu_si256(
                    distances.as_mut_ptr().add(part * 8) as *mut __m256i,
                    ordered,
                );
            }
            while starts != 0 {
                let start = starts.trailing_zeros();
                starts &= starts - 1;
                // `trailing_zeros` of no bits is 32, the end of the group.
                let length = starts.trailing_zeros() - start;
                *histogram.add(distances[start as usize] as usize) += length;
            }
        }
    }

    /// The row walk, `WIDE` pixels per mask test.
    ///
    /// Inlined into its callers so that it is compiled with their CPU features.
    ///
    /// SAFETY: AVX2, three slices of one length, a histogram with one bin per
    /// possible distance, and `candidates` accepting every `index` that has
    /// `WIDE` pixels left.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn walk<const WIDE: usize>(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        histogram: &mut [u32],
        lookup: &LookupTable,
        threshold: u16,
        mut hits: u32,
        candidates: impl Fn(usize) -> u64,
    ) -> u32 {
        unsafe {
            let count = reds.len();
            let min_spread_wide = threshold as i32;
            let mut index = 0usize;
            while index + WIDE <= count {
                // The distances are formed a vector at a time and counted from a
                // small array, or in one store when the group is all one bin.
                let mut offset = index;
                while offset < index + WIDE {
                    // SAFETY: the largest distance is `MAX_D2`, the last bin.
                    count32(
                        reds.as_ptr().add(offset),
                        greens.as_ptr().add(offset),
                        blues.as_ptr().add(offset),
                        histogram.as_mut_ptr(),
                        0,
                    );
                    offset += 32;
                }
                // A threshold of 256 leaves no candidates, but the byte
                // compare can only test up to 255.
                if hits < MASK_HIT_CAP && threshold <= 255 {
                    let bits = candidates(index);
                    // Only the candidates are probed, a gather at a time.
                    for part in (0..WIDE).step_by(32) {
                        let chunk = (bits >> part) as u32;
                        if chunk != 0 {
                            hits += lookup.count32_avx2(
                                reds.as_ptr().add(index + part),
                                greens.as_ptr().add(index + part),
                                blues.as_ptr().add(index + part),
                                chunk,
                            );
                        }
                    }
                    hits = hits.min(MASK_HIT_CAP);
                }
                index += WIDE;
            }
            // The rest of the row in groups of thirty-two, the last one ending
            // at the row's end and skipping the pixels already counted.
            let min_spread = _mm256_set1_epi8(threshold.min(255) as u8 as i8);
            while index < count && count >= 32 {
                let at = index.min(count - 32);
                let skip = (index - at) as u32;
                // SAFETY: as above, and `at + 32 <= count`.
                count32(
                    reds.as_ptr().add(at),
                    greens.as_ptr().add(at),
                    blues.as_ptr().add(at),
                    histogram.as_mut_ptr(),
                    skip,
                );
                if hits < MASK_HIT_CAP && threshold <= 255 {
                    let bits = candidates_avx2(reds, greens, blues, at, min_spread) as u32
                        & u32::MAX << skip;
                    if bits != 0 {
                        hits += lookup.count32_avx2(
                            reds.as_ptr().add(at),
                            greens.as_ptr().add(at),
                            blues.as_ptr().add(at),
                            bits,
                        );
                    }
                    hits = hits.min(MASK_HIT_CAP);
                }
                index = at + 32;
            }
            // A row narrower than one group goes one pixel at a time.
            while index < count {
                let (red, green, blue) = (reds[index], greens[index], blues[index]);
                // SAFETY: as above.
                *histogram.get_unchecked_mut(distance_squared(red, green, blue)) += 1;
                if hits < MASK_HIT_CAP {
                    let high = red.max(green).max(blue) as i32;
                    let low = red.min(green).min(blue) as i32;
                    if high - low >= min_spread_wide && lookup.contains(blue, green, red) {
                        hits += 1;
                    }
                }
                index += 1;
            }
            hits
        }
    }

    /// SAFETY: as [`row`], with the `avx2` feature.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn row_avx2(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        histogram: &mut [u32],
        lookup: &LookupTable,
        threshold: u16,
        hits: u32,
    ) -> u32 {
        // 256 means "nothing can hit"; narrowing that to `u8` would wrap to
        // zero and make every pixel a candidate.
        let min_spread = _mm256_set1_epi8(threshold.min(255) as u8 as i8);
        // SAFETY: the caller's contract, and `walk` only passes indices with
        // 32 pixels left.
        unsafe {
            walk::<32>(
                reds,
                greens,
                blues,
                histogram,
                lookup,
                threshold,
                hits,
                |index| candidates_avx2(reds, greens, blues, index, min_spread),
            )
        }
    }

    /// SAFETY: as [`row`], with the `avx512bw` feature.
    #[target_feature(enable = "avx512bw")]
    unsafe fn row_avx512(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        histogram: &mut [u32],
        lookup: &LookupTable,
        threshold: u16,
        hits: u32,
    ) -> u32 {
        // 256 means "nothing can hit"; narrowing that to `u8` would wrap to
        // zero and make every pixel a candidate.
        let min_spread = _mm512_set1_epi8(threshold.min(255) as u8 as i8);
        // SAFETY: the caller's contract, and `walk` only passes indices with
        // 64 pixels left.
        unsafe {
            walk::<64>(
                reds,
                greens,
                blues,
                histogram,
                lookup,
                threshold,
                hits,
                |index| candidates_avx512(reds, greens, blues, index, min_spread),
            )
        }
    }

    /// Count one row, continuing from the hits counted so far.
    ///
    /// SAFETY: the three slices are the same length, and the histogram holds
    /// one bin per possible distance.
    pub(super) unsafe fn row(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        histogram: &mut [u32],
        lookup: &LookupTable,
        threshold: u16,
        hits: u32,
    ) -> u32 {
        // SAFETY: each kernel runs only after its feature was detected.
        unsafe {
            if is_x86_feature_detected!("avx512bw") {
                row_avx512(reds, greens, blues, histogram, lookup, threshold, hits)
            } else if is_x86_feature_detected!("avx2") {
                row_avx2(reds, greens, blues, histogram, lookup, threshold, hits)
            } else {
                super::scalar::row(reds, greens, blues, histogram, lookup, threshold, hits)
            }
        }
    }
}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod tests {
    use super::super::{HISTOGRAM_LEN, MASK_HIT_CAP};
    use super::*;

    /// A deterministic byte stream, so a failure can be replayed.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> u8 {
            let mut state = self.0;
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            self.0 = state;
            (state >> 24) as u8
        }
    }

    fn row_of(kind: u8, length: usize, seed: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut stream = Stream(seed);
        let mut reds = Vec::with_capacity(length);
        let mut greens = Vec::with_capacity(length);
        let mut blues = Vec::with_capacity(length);
        for index in 0..length {
            let (red, green, blue) = match kind {
                0 => (stream.next(), stream.next(), stream.next()),
                1 => {
                    let grey = 100 + (index % 3) as u8;
                    (grey, grey + (index % 2) as u8, grey)
                }
                _ => (17, 17, 17),
            };
            reds.push(red);
            greens.push(green);
            blues.push(blue);
        }
        (reds, greens, blues)
    }

    fn tables() -> [LookupTable; 2] {
        let sparse: Vec<bool> = (0..(1 << 16)).map(|index| index % 3 == 0).collect();
        let dense: Vec<bool> = (0..crate::lookup::MASK_ELEMENTS)
            .map(|index| index % 4 != 0)
            .collect();
        [
            LookupTable::from_bool_slice(&sparse, 2),
            LookupTable::from_bool_slice(&dense, 2),
        ]
    }

    /// The vector scan has to leave the same histogram and report the same
    /// capped hit count as the scalar one, on every row shape and tail length,
    /// including a count that starts at or beyond the cap.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn the_vector_scan_matches_the_scalar_one() {
        let thresholds = [0u16, 2, 5, 128, 255, 256];
        for lookup in &tables() {
            for length in [
                1usize, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 512, 513, 1000,
                4096,
            ] {
                for kind in 0..3u8 {
                    let (reds, greens, blues) = row_of(kind, length, 0x2468_1357_9abc_def0);
                    for threshold in thresholds {
                        for start in [0u32, MASK_HIT_CAP - 3, MASK_HIT_CAP] {
                            let mut want = vec![0u32; HISTOGRAM_LEN];
                            let mut got = vec![0u32; HISTOGRAM_LEN];
                            let expected = scalar::row(
                                &reds, &greens, &blues, &mut want, lookup, threshold, start,
                            );
                            // SAFETY: the slices are one length and the histogram has
                            // a bin per distance.
                            let actual = unsafe {
                                vector::row(
                                    &reds, &greens, &blues, &mut got, lookup, threshold, start,
                                )
                            };
                            assert_eq!(
                                actual, expected,
                                "hits of a {length} pixel row of kind {kind} at {threshold} from {start}"
                            );
                            assert!(want == got, "histogram of a {length} pixel row");
                            #[cfg(target_arch = "x86_64")]
                            if is_x86_feature_detected!("avx2") {
                                got.fill(0);
                                // SAFETY: AVX2 was detected; otherwise as above.
                                let actual = unsafe {
                                    x86::row_avx2(
                                        &reds, &greens, &blues, &mut got, lookup, threshold, start,
                                    )
                                };
                                assert_eq!(actual, expected, "AVX2 hits of {length} pixels");
                                assert!(want == got, "AVX2 histogram of {length} pixels");
                            }
                        }
                    }
                }
            }
        }
    }
}
