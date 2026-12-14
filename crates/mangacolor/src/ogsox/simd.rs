//! The per-tile pixel kernels: NEON on aarch64, AVX2 or AVX-512 on x86-64, and the
//! portable scalar reference beside them.
//!
//! Two measurements drive this file.  The chroma pass is a long chain of `f32`
//! work per pixel with no room left to overlap, and the hit pass is dominated
//! by pages where almost nothing can pass at all: a near-gray manga page asks
//! sixteen pixels at a time whether any of them could possibly be a hit, and
//! for the pages this filter exists to answer, the answer is usually no.
//!
//! Both kernels give the scalar loop's answer exactly:
//!
//! * the chroma sums are integers (see `CHROMA_UNIT`), so the order a vector
//!   adds them in cannot change them.  A vector splits each chroma as
//!   `high * 2^17 + low`, two integers below `2^17` whose products fit the
//!   widening `u32` multiplies, and [`Chroma::add_split`] puts them back;
//! * the hit count is only ever read through `min(hits, 1024)`, so counting a
//!   row before comparing against the cap is the same answer as stopping at
//!   the pixel the scalar loop would have stopped at.
//!
//! The vector chroma is built from the integer form of the graph's squared
//! chroma, `4*(R-G)^2 + (R+G-2B)^2`, which is exactly four times the `f32`
//! value the scalar path builds.  `sqrt(4s)/570` rounds to the same `f32` as
//! `sqrt(s)/285`: scaling by a power of two is exact, and round-to-nearest
//! commutes with it.  Every intermediate is a small exact integer, so the
//! integer form loses nothing on the way in.

use crate::error::Result;
use crate::lookup::LookupTable;
use crate::rgb::{PlanarScratch, RgbView};
use std::time::{Duration, Instant};

use super::{MASK_HIT_CAP, TILE, fixed_chroma};

/// The graph's squared chroma, four times the `f32` value it computes.
#[inline]
pub(super) fn squared_chroma_4(red: u8, green: u8, blue: u8) -> i32 {
    let red = red as i32;
    let green = green as i32;
    let blue = blue as i32;
    let dx = red - green;
    let yb = red + green - 2 * blue;
    4 * dx * dx + yb * yb
}

/// The graph's clipped chroma, from [`squared_chroma_4`].
#[inline]
pub(super) fn chroma_of_squared_4(squared: i32) -> f32 {
    ((squared as f32).sqrt() / 570.0f32).min(1.0f32)
}

/// Squared chromas below this are answered from [`small_chromas`].
const SMALL_CHROMAS: usize = 1024;

/// [`chroma_of_squared_4`] in `CHROMA_UNIT`s for every squared chroma below
/// [`SMALL_CHROMAS`], which on a scanned page is nearly every one that is not
/// zero.
///
/// This replaces the square root and the division, which share one divider,
/// and every conversion after them: a small chroma is below `2^29` units, so
/// it and its square are plain integer lanes.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn small_chromas() -> &'static [u32; SMALL_CHROMAS] {
    static TABLE: std::sync::OnceLock<[u32; SMALL_CHROMAS]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|squared| fixed_chroma(chroma_of_squared_4(squared as i32)) as u32)
    })
}

/// Whether one pixel is a lookup hit.
#[inline]
fn counts_as_hit(lookup: &LookupTable, threshold: u16, red: u8, green: u8, blue: u8) -> bool {
    let high = red.max(green).max(blue) as i32;
    let low = red.min(green).min(blue) as i32;
    high - low >= threshold as i32 && lookup.contains(blue, green, red)
}

/// One frame's per-tile aggregates, walked a band at a time.
///
/// A tile at a time reads 512 bytes of every 3 KiB row and hands the
/// prefetcher a 3 KiB stride; a band at a time reads each plane
/// contiguously, and the band's 4.5 MB is still in the last-level cache when
/// the timed hit scan re-reads it.  The per-tile lanes are fed the same row-major
/// pixels in the same order either way, so the order the *tiles* are visited
/// in is not part of any answer.
pub(super) struct Sweep {
    /// Each tile's eight lane sums, squared sums and maximum.
    pub chromas: Vec<Chroma>,
    /// Each tile's lookup hits, capped as the graph caps them.
    pub hits: Vec<u32>,
    /// Time spent in the chroma walk, for the `debug` line.
    pub chroma_time: Duration,
    /// Time spent in the hit scan, for the `debug` line.
    pub hits_time: Duration,
}

/// Each band's first and one-past-last frame row.
///
/// The windows come from `origins` because `tile_starts` is NumPy's linspace
/// and adjacent bands overlap whenever a dimension is not a multiple of 512.
fn bands(
    origins: &[(usize, usize)],
    across: usize,
    height: usize,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..origins.len() / across).map(move |band| {
        let start = origins[band * across].0;
        (start, (start + TILE).min(height))
    })
}

/// Feed one frame row to every tile of its band: the chroma lanes, and the
/// hits too when `hits` is given.
///
/// `origins`, `chromas` and `hits` are the band's own tiles.
#[allow(clippy::too_many_arguments)]
#[inline]
fn sweep_row(
    reds: &[u8],
    greens: &[u8],
    blues: &[u8],
    origins: &[(usize, usize)],
    chromas: &mut [Chroma],
    mut hits: Option<&mut [u32]>,
    lookup: &LookupTable,
    threshold: u16,
) {
    let width = reds.len();
    for (column, &(_, left)) in origins.iter().enumerate() {
        let columns = TILE.min(width - left);
        let (red, green, blue) = (
            &reds[left..left + columns],
            &greens[left..left + columns],
            &blues[left..left + columns],
        );
        let chroma = &mut chromas[column];
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        // SAFETY: the three rows are one length, which is all the kernels ask.
        unsafe {
            vector::accumulate_row(red, green, blue, chroma);
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        scalar::accumulate_row(red, green, blue, chroma);
        // Past the cap the count cannot change a feature, as in `tile_hits`.
        if let Some(hits) = hits.as_deref_mut()
            && hits[column] < MASK_HIT_CAP
        {
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            // SAFETY: as above.
            unsafe {
                hits[column] += vector::row_hits(red, green, blue, lookup, threshold);
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            {
                hits[column] += scalar::row_hits(red, green, blue, lookup, threshold);
            }
        }
    }
}

/// One tile's chroma sums, exact, and its maximum.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Chroma {
    /// The sum of the chromas, in `CHROMA_UNIT`s.
    pub sum: u64,
    /// The sum of their squares, in `CHROMA_UNIT`s squared.
    pub squared_sum: u128,
    /// The largest chroma.
    pub maximum: f32,
}

impl Chroma {
    /// Add one pixel's chroma.
    #[inline]
    fn add(&mut self, value: f32) {
        let fixed = fixed_chroma(value);
        self.sum += fixed;
        self.squared_sum += u128::from(fixed) * u128::from(fixed);
        if value > self.maximum {
            self.maximum = value;
        }
    }

    /// Add a vector walk's sums, each chroma split as `high * 2^17 + low`:
    /// `v = high * 2^17 + low` and `v^2 = high^2 * 2^34 + high * low * 2^18 +
    /// low^2`.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    #[inline]
    fn add_split(&mut self, split: Split) {
        self.sum += (split.high << 17) + split.low;
        self.squared_sum += (u128::from(split.high_high) << 34)
            + (u128::from(split.high_low) << 18)
            + u128::from(split.low_low);
    }
}

/// A run of chromas summed in split form, for [`Chroma::add_split`].
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
struct Split {
    high: u64,
    low: u64,
    high_high: u64,
    high_low: u64,
    low_low: u64,
}

/// Rows of an interleaved frame [`sweep_interleaved`] splits at a time, so a
/// strip's planes are still in the L2 cache when its rows are walked.
const STRIP_ROWS: usize = 32;

/// [`sweep_tiles`] straight from an interleaved RGB or RGBA frame, split into
/// `planes` a strip of rows at a time; the rows reach the tiles in the same
/// order, so the sweep is the same.  Also returns whether every pixel was
/// exactly gray.
///
/// The caller has checked that `pixels` holds `width * height * channels`
/// bytes.
#[allow(clippy::too_many_arguments)]
pub(super) fn sweep_interleaved(
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    planes: &mut PlanarScratch,
    origins: &[(usize, usize)],
    across: usize,
    lookup: &LookupTable,
    threshold: u16,
) -> Result<(Sweep, bool)> {
    let mut chromas = vec![Chroma::default(); origins.len()];
    let mut hits = vec![0u32; origins.len()];
    let row_bytes = width * channels;
    let mut gray = true;
    for (band, (start, end)) in bands(origins, across, height).enumerate() {
        let tiles = band * across..(band + 1) * across;
        // Rows two bands share are split once for each.
        for top in (start..end).step_by(STRIP_ROWS) {
            let rows = STRIP_ROWS.min(end - top);
            planes.adopt(
                &pixels[top * row_bytes..(top + rows) * row_bytes],
                width,
                rows,
                channels,
            )?;
            gray &= planes.is_gray();
            let strip = planes.view()?;
            for y in 0..rows {
                sweep_row(
                    strip.red.row(y),
                    strip.green.row(y),
                    strip.blue.row(y),
                    &origins[tiles.clone()],
                    &mut chromas[tiles.clone()],
                    Some(&mut hits[tiles.clone()]),
                    lookup,
                    threshold,
                );
            }
        }
    }
    let sweep = Sweep {
        chromas,
        hits,
        chroma_time: Duration::ZERO,
        hits_time: Duration::ZERO,
    };
    Ok((sweep, gray))
}

/// Walk every tile of a frame, band by band.
///
/// `across` is the number of tiles a band holds; the band windows are derived
/// from `origins` because `tile_starts` is NumPy's linspace and adjacent bands
/// overlap whenever a dimension is not a multiple of 512.
///
/// Each row's hits are counted right after its chroma, while the row is still
/// in L1.  A `timed` run keeps the hit scan as its own pass so the two stages
/// can be measured apart; the counts are integers, so both give one answer.
pub(super) fn sweep_tiles(
    rgb: &RgbView<'_>,
    origins: &[(usize, usize)],
    across: usize,
    lookup: &LookupTable,
    threshold: u16,
    timed: bool,
) -> Sweep {
    let width = rgb.width();
    let height = rgb.height();
    let mut chromas = vec![Chroma::default(); origins.len()];
    let mut hits = vec![0u32; origins.len()];
    let mut chroma_time = Duration::ZERO;
    let mut hits_time = Duration::ZERO;
    for (band, (start, end)) in bands(origins, across, height).enumerate() {
        let started = timed.then(Instant::now);
        for y in start..end {
            sweep_row(
                rgb.red.row(y),
                rgb.green.row(y),
                rgb.blue.row(y),
                &origins[band * across..(band + 1) * across],
                &mut chromas[band * across..(band + 1) * across],
                (!timed).then_some(&mut hits[band * across..(band + 1) * across]),
                lookup,
                threshold,
            );
        }
        if let Some(started) = started {
            chroma_time += started.elapsed();
        }
        if !timed {
            continue;
        }
        // The band was just read; the hit scan re-reads it a tile at a time
        // from the last-level cache rather than from memory.
        let started = Instant::now();
        for column in 0..across {
            let tile = band * across + column;
            let (top, left) = origins[tile];
            let rows = TILE.min(height - top);
            let columns = TILE.min(width - left);
            hits[tile] = tile_hits(rgb, lookup, top, left, rows, columns, threshold);
        }
        hits_time += started.elapsed();
    }
    Sweep {
        chromas,
        hits,
        chroma_time,
        hits_time,
    }
}

/// One tile's lookup hits, stopping at the graph's cap.
pub(super) fn tile_hits(
    rgb: &RgbView<'_>,
    lookup: &LookupTable,
    top: usize,
    left: usize,
    rows: usize,
    columns: usize,
    threshold: u16,
) -> u32 {
    let mut hits = 0u32;
    for y in top..top + rows {
        let reds = &rgb.red.row(y)[left..left + columns];
        let greens = &rgb.green.row(y)[left..left + columns];
        let blues = &rgb.blue.row(y)[left..left + columns];
        // SAFETY: as in `sweep_tiles`.
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        unsafe {
            hits += vector::row_hits(reds, greens, blues, lookup, threshold);
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            hits += scalar::row_hits(reds, greens, blues, lookup, threshold);
        }
        if hits >= MASK_HIT_CAP {
            // Every mask ratio is capped at 1024, so the count past the cap
            // cannot change a feature and the rest of the tile is not read.
            return MASK_HIT_CAP;
        }
    }
    hits
}

/// The portable kernels, one pixel at a time.
///
/// This is the reference order the vector paths have to reproduce, and it is
/// what a host without NEON or AVX2 runs.  Where a vector kernel is compiled in it
/// is the documented definition rather than the code that runs, which is why it
/// may be unused.
#[cfg_attr(any(target_arch = "aarch64", target_arch = "x86_64"), allow(dead_code))]
mod scalar {
    use super::{Chroma, chroma_of_squared_4, counts_as_hit, squared_chroma_4};
    use crate::lookup::LookupTable;

    /// Add one row of chroma to the tile's sums.
    pub(super) fn accumulate_row(reds: &[u8], greens: &[u8], blues: &[u8], chroma: &mut Chroma) {
        for index in 0..reds.len() {
            chroma.add(chroma_of_squared_4(squared_chroma_4(
                reds[index],
                greens[index],
                blues[index],
            )));
        }
    }

    /// Count one row's lookup hits.
    pub(super) fn row_hits(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        lookup: &LookupTable,
        threshold: u16,
    ) -> u32 {
        let mut hits = 0u32;
        for index in 0..reds.len() {
            if counts_as_hit(lookup, threshold, reds[index], greens[index], blues[index]) {
                hits += 1;
            }
        }
        hits
    }
}

/// The aarch64 kernels.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{Chroma, Split, chroma_of_squared_4, counts_as_hit, squared_chroma_4};
    use crate::lookup::LookupTable;

    /// How many pixels one chroma iteration covers.
    const STEP: usize = 8;
    /// How many pixels one spread test covers.
    const WIDE: usize = 16;

    /// The graph's squared chroma for four pixels, four times the `f32` value.
    ///
    /// SAFETY: NEON is part of the aarch64 baseline, so every intrinsic here
    /// is available unconditionally.
    #[inline]
    unsafe fn squared4(red: int32x4_t, green: int32x4_t, blue: int32x4_t) -> int32x4_t {
        unsafe {
            let dx = vsubq_s32(red, green);
            let twice_dx = vshlq_n_s32(dx, 1);
            let yb = vsubq_s32(vaddq_s32(red, green), vshlq_n_s32(blue, 1));
            vaddq_s32(vmulq_s32(twice_dx, twice_dx), vmulq_s32(yb, yb))
        }
    }

    /// The graph's clipped chroma for four pixels, from their squared chroma.
    ///
    /// SAFETY: as [`squared4`].
    #[inline]
    unsafe fn chroma4(squared: int32x4_t) -> float32x4_t {
        unsafe {
            // One correctly rounded square root and one correctly rounded
            // division, which are the two operations the scalar path performs.
            let value = vdivq_f32(vsqrtq_f32(vcvtq_f32_s32(squared)), vdupq_n_f32(570.0));
            vminq_f32(value, vdupq_n_f32(1.0))
        }
    }

    /// Split eight loaded samples into two four-lane integers.
    ///
    /// SAFETY: as [`chroma4`].
    #[inline]
    unsafe fn widen(samples: uint8x8_t) -> (int32x4_t, int32x4_t) {
        unsafe {
            let wide = vmovl_u8(samples);
            (
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(wide))),
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(wide))),
            )
        }
    }

    /// Four chromas as `high * 2^17 + low` in `CHROMA_UNIT`s: `high` is the
    /// whole part of `v * 2^16` and `low` the fraction left, times `2^17`.
    /// Every step is exact, and both conversions truncate.
    ///
    /// SAFETY: as [`chroma4`].
    #[inline]
    unsafe fn split4(value: float32x4_t) -> (uint32x4_t, uint32x4_t) {
        unsafe {
            let scaled = vmulq_n_f32(value, 65536.0);
            let high = vcvtq_u32_f32(scaled);
            let fraction = vsubq_f32(scaled, vcvtq_f32_u32(high));
            (high, vcvtq_u32_f32(vmulq_n_f32(fraction, 131072.0)))
        }
    }

    /// Add one row of chroma to the tile's sums.
    ///
    /// The `u32` sums hold a row of up to `2^15` pixels, and a tile row is 512.
    ///
    /// SAFETY: `reds`, `greens` and `blues` are the same length.
    pub(super) unsafe fn accumulate_row(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        chroma: &mut Chroma,
    ) {
        unsafe {
            let count = reds.len();
            let mut index = 0usize;
            let mut high_sum = vdupq_n_u32(0);
            let mut low_sum = vdupq_n_u32(0);
            let mut high_high = vdupq_n_u64(0);
            let mut high_low = vdupq_n_u64(0);
            let mut low_low = vdupq_n_u64(0);
            // Chroma is never negative, so zero is a valid identity to start from.
            let mut running_maximum = vdupq_n_f32(0.0);
            while index + STEP <= count {
                let (red_low, red_high) = widen(vld1_u8(reds.as_ptr().add(index)));
                let (green_low, green_high) = widen(vld1_u8(greens.as_ptr().add(index)));
                let (blue_low, blue_high) = widen(vld1_u8(blues.as_ptr().add(index)));
                let squared_low = squared4(red_low, green_low, blue_low);
                let squared_high = squared4(red_high, green_high, blue_high);
                // A gray group adds zero to every sum and cannot raise the
                // maximum.  A page of paper and ink is mostly such groups, and
                // this skips the square root and the division for them.
                if vmaxvq_s32(vorrq_s32(squared_low, squared_high)) == 0 {
                    index += STEP;
                    continue;
                }
                for value in [chroma4(squared_low), chroma4(squared_high)] {
                    let (high, low) = split4(value);
                    high_sum = vaddq_u32(high_sum, high);
                    low_sum = vaddq_u32(low_sum, low);
                    high_high = vmlal_u32(high_high, vget_low_u32(high), vget_low_u32(high));
                    high_high = vmlal_high_u32(high_high, high, high);
                    high_low = vmlal_u32(high_low, vget_low_u32(high), vget_low_u32(low));
                    high_low = vmlal_high_u32(high_low, high, low);
                    low_low = vmlal_u32(low_low, vget_low_u32(low), vget_low_u32(low));
                    low_low = vmlal_high_u32(low_low, low, low);
                    running_maximum = vmaxq_f32(running_maximum, value);
                }
                index += STEP;
            }
            chroma.add_split(Split {
                high: u64::from(vaddvq_u32(high_sum)),
                low: u64::from(vaddvq_u32(low_sum)),
                high_high: vaddvq_u64(high_high),
                high_low: vaddvq_u64(high_low),
                low_low: vaddvq_u64(low_low),
            });
            chroma.maximum = chroma.maximum.max(vmaxvq_f32(running_maximum));
            // The remainder is shorter than one group.
            while index < count {
                chroma.add(chroma_of_squared_4(squared_chroma_4(
                    reds[index],
                    greens[index],
                    blues[index],
                )));
                index += 1;
            }
        }
    }

    /// Count one row's lookup hits.
    ///
    /// The spread test is answered sixteen pixels at a time, and only a group
    /// with at least one candidate reaches the lookup.
    ///
    /// SAFETY: `reds`, `greens` and `blues` are the same length.
    pub(super) unsafe fn row_hits(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        lookup: &LookupTable,
        threshold: u16,
    ) -> u32 {
        unsafe {
            // 256 means "nothing can hit"; narrowing that to `u8` would
            // wrap to zero and make every pixel a candidate.
            let min_spread = vdupq_n_u8(threshold.min(255) as u8);
            let mut hits = 0u32;
            let count = reds.len();
            let mut index = 0usize;
            while index + WIDE <= count {
                let red = vld1q_u8(reds.as_ptr().add(index));
                let green = vld1q_u8(greens.as_ptr().add(index));
                let blue = vld1q_u8(blues.as_ptr().add(index));
                let spread = vsubq_u8(
                    vmaxq_u8(vmaxq_u8(red, green), blue),
                    vminq_u8(vminq_u8(red, green), blue),
                );
                // One bit per candidate, at `4 * i + 3`, as NEON's `movemask`.
                // Most groups have none, which is the usual answer on a page
                // that is only nominally r,g,b.
                let nibbles = vshrn_n_u16::<4>(vreinterpretq_u16_u8(vcgeq_u8(spread, min_spread)));
                let mut bits =
                    vget_lane_u64::<0>(vreinterpret_u64_u8(nibbles)) & 0x8888_8888_8888_8888;
                while bits != 0 {
                    let offset = index + (bits.trailing_zeros() / 4) as usize;
                    bits &= bits - 1;
                    // The spread test is already answered for a candidate.
                    if lookup.contains(blues[offset], greens[offset], reds[offset]) {
                        hits += 1;
                    }
                }
                index += WIDE;
            }
            while index < count {
                if counts_as_hit(lookup, threshold, reds[index], greens[index], blues[index]) {
                    hits += 1;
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

/// The x86-64 kernels, selected at run time.
///
/// AVX-512 keeps the AVX2 chroma kernel, because a 512-bit square root and
/// division issue at half the rate of a 256-bit one.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{
        Chroma, SMALL_CHROMAS, chroma_of_squared_4, counts_as_hit, small_chromas, squared_chroma_4,
    };
    use crate::lookup::LookupTable;

    /// How many pixels one chroma iteration covers.
    const STEP: usize = 8;
    /// How many pixels one AVX2 spread test covers.
    const WIDE: usize = 32;

    /// The graph's clipped chroma for eight pixels.
    ///
    /// SAFETY: the CPU has AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn squared8(red: __m256i, green: __m256i, blue: __m256i) -> __m256i {
        let dx = _mm256_sub_epi32(red, green);
        let twice_dx = _mm256_slli_epi32::<1>(dx);
        let yb = _mm256_sub_epi32(_mm256_add_epi32(red, green), _mm256_slli_epi32::<1>(blue));
        // Both terms fit an `i16`: one in each half of the lane, and `madd`
        // gives the sum of their squares in one operation instead of two
        // 32-bit multiplies.
        let pair = _mm256_or_si256(
            _mm256_and_si256(twice_dx, _mm256_set1_epi32(0xffff)),
            _mm256_slli_epi32::<16>(yb),
        );
        _mm256_madd_epi16(pair, pair)
    }

    /// The graph's clipped chroma for eight pixels.
    ///
    /// SAFETY: the CPU has AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn chroma8(squared: __m256i) -> __m256 {
        // One correctly rounded square root and one correctly rounded
        // division, which are the two operations the scalar path performs.
        let value = _mm256_div_ps(
            _mm256_sqrt_ps(_mm256_cvtepi32_ps(squared)),
            _mm256_set1_ps(570.0),
        );
        _mm256_min_ps(value, _mm256_set1_ps(1.0))
    }

    /// Eight samples widened to eight `i32`.
    ///
    /// SAFETY: AVX2, and eight bytes readable at `pointer`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load8(pointer: *const u8) -> __m256i {
        unsafe { _mm256_cvtepu8_epi32(_mm_loadl_epi64(pointer as *const __m128i)) }
    }

    /// Sixteen samples widened to sixteen `i32`.
    ///
    /// SAFETY: AVX-512F, and sixteen bytes readable at `pointer`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load16(pointer: *const u8) -> __m512i {
        unsafe { _mm512_cvtepu8_epi32(_mm_loadu_si128(pointer as *const __m128i)) }
    }

    /// The graph's squared chroma for sixteen pixels.
    ///
    /// SAFETY: the CPU has AVX-512F.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn squared16(red: __m512i, green: __m512i, blue: __m512i) -> __m512i {
        let dx = _mm512_sub_epi32(red, green);
        let twice_dx = _mm512_slli_epi32::<1>(dx);
        let yb = _mm512_sub_epi32(_mm512_add_epi32(red, green), _mm512_slli_epi32::<1>(blue));
        _mm512_add_epi32(
            _mm512_mullo_epi32(twice_dx, twice_dx),
            _mm512_mullo_epi32(yb, yb),
        )
    }

    /// The largest of the eight lanes.
    ///
    /// SAFETY: the CPU has AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn horizontal_max(value: __m256i) -> i32 {
        let mut lanes = [0i32; 8];
        // SAFETY: `lanes` is 32 bytes.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, value) };
        lanes.into_iter().max().unwrap_or(0)
    }

    /// The sum of four `u64` lanes, which may not fit one `u64` together.
    ///
    /// SAFETY: the CPU has AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_u64(value: __m256i) -> u128 {
        let mut lanes = [0u64; 4];
        // SAFETY: `lanes` is 32 bytes.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, value) };
        lanes.into_iter().map(u128::from).sum()
    }

    /// The longest row the sums below hold; [`accumulate`] splits longer ones.
    const ROW: usize = 512;

    /// One row's running sums.  Every one is exact.
    ///
    /// Groups of small chromas add to `u64` lanes in `CHROMA_UNIT`s: a small
    /// chroma is below `2^29` units and its square below `2^57.7`, so a lane
    /// of `ROW / 8` of them stays below `2^64`.
    ///
    /// Other groups add to `f64` lanes, low four pixels and high four.  A
    /// chroma is a multiple of `2^-33` no larger than one, so a row of them
    /// needs at most 42 bits.  Its square is exact in `f64` and is split at
    /// `2^-39` into `upper`, a multiple of `2^-39` no larger than one, and
    /// `lower`, a multiple of `2^-66` no larger than `2^-40` either way: a row
    /// of each needs at most 48 and 35 bits.
    ///
    /// The maximum is kept as the largest squared chroma, which orders the
    /// chromas the same way.
    struct Sums {
        small: __m256i,
        small_squared: __m256i,
        sum: [__m256d; 2],
        upper: [__m256d; 2],
        lower: [__m256d; 2],
        maximum: __m256i,
    }

    /// Adding and then subtracting this rounds a value below `2^12` to the
    /// nearest multiple of `2^-39`: the sum lies in `[2^13, 2^14)`, whose
    /// spacing is `2^-39`.
    const UPPER_ROUNDING: f64 = 1.5 * 8192.0;

    /// The sum of four `f64` lanes; exact, because every partial sum is.
    ///
    /// SAFETY: the CPU has AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sum_f64(value: [__m256d; 2]) -> f64 {
        let mut lanes = [0f64; 4];
        // SAFETY: `lanes` is 32 bytes.
        unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), _mm256_add_pd(value[0], value[1])) };
        lanes.iter().sum()
    }

    /// Add eight pixels to the row's sums.
    ///
    /// A gray group adds zero to every sum and cannot raise the maximum.  A
    /// page of paper and ink is mostly such groups, and this skips the square
    /// root and the division for them.
    ///
    /// SAFETY: the CPU has AVX2.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn step(squared: __m256i, small: *const u32, sums: &mut Sums) {
        unsafe {
            let all_gray =
                _mm256_movemask_epi8(_mm256_cmpeq_epi32(squared, _mm256_setzero_si256())) == -1;
            if all_gray {
                return;
            }
            let all_small = _mm256_movemask_epi8(_mm256_cmpgt_epi32(
                _mm256_set1_epi32(SMALL_CHROMAS as i32),
                squared,
            )) == -1;
            sums.maximum = _mm256_max_epi32(sums.maximum, squared);
            if all_small {
                let fixed = _mm256_i32gather_epi32::<4>(small as *const i32, squared);
                let odd = _mm256_srli_epi64::<32>(fixed);
                let even = _mm256_and_si256(fixed, _mm256_set1_epi64x(u32::MAX as i64));
                sums.small = _mm256_add_epi64(sums.small, _mm256_add_epi64(even, odd));
                let squares =
                    _mm256_add_epi64(_mm256_mul_epu32(fixed, fixed), _mm256_mul_epu32(odd, odd));
                sums.small_squared = _mm256_add_epi64(sums.small_squared, squares);
                return;
            }
            let value = chroma8(squared);
            let rounding = _mm256_set1_pd(UPPER_ROUNDING);
            for (half, wide) in [
                _mm256_cvtps_pd(_mm256_castps256_ps128(value)),
                _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(value)),
            ]
            .into_iter()
            .enumerate()
            {
                // Separate multiply and adds: the rounding needs each result
                // rounded on its own.
                let square = _mm256_mul_pd(wide, wide);
                let upper = _mm256_sub_pd(_mm256_add_pd(square, rounding), rounding);
                let lower = _mm256_sub_pd(square, upper);
                sums.sum[half] = _mm256_add_pd(sums.sum[half], wide);
                sums.upper[half] = _mm256_add_pd(sums.upper[half], upper);
                sums.lower[half] = _mm256_add_pd(sums.lower[half], lower);
            }
        }
    }

    /// The sixteen-pixel loop, returning how many pixels it took.
    ///
    /// The widening of six bytes to i32 is three port-5 operations either way,
    /// and halving their number per pixel is what AVX-512 buys here.
    ///
    /// SAFETY: AVX-512F, and three slices of one length.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn accumulate_wide(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        small: *const u32,
        sums: &mut Sums,
    ) -> usize {
        unsafe {
            let mut index = 0usize;
            while index + 16 <= reds.len() {
                let squared = squared16(
                    load16(reds.as_ptr().add(index)),
                    load16(greens.as_ptr().add(index)),
                    load16(blues.as_ptr().add(index)),
                );
                step(_mm512_castsi512_si256(squared), small, sums);
                step(_mm512_extracti64x4_epi64::<1>(squared), small, sums);
                index += 16;
            }
            index
        }
    }

    /// Add one row of chroma to the tile's sums.
    ///
    /// SAFETY: `reds`, `greens` and `blues` are the same length.
    pub(super) unsafe fn accumulate_row(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        chroma: &mut Chroma,
    ) {
        // SAFETY: each kernel runs only after its feature was detected.
        unsafe {
            if is_x86_feature_detected!("avx512f") {
                accumulate_row_avx512(reds, greens, blues, chroma)
            } else if is_x86_feature_detected!("avx2") {
                accumulate_row_avx2(reds, greens, blues, chroma)
            } else {
                super::scalar::accumulate_row(reds, greens, blues, chroma)
            }
        }
    }

    /// SAFETY: as [`accumulate_row`], with AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn accumulate_row_avx2(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        chroma: &mut Chroma,
    ) {
        unsafe { accumulate::<false>(reds, greens, blues, chroma) }
    }

    /// SAFETY: as [`accumulate_row`], with AVX-512F.
    #[target_feature(enable = "avx512f")]
    unsafe fn accumulate_row_avx512(reds: &[u8], greens: &[u8], blues: &[u8], chroma: &mut Chroma) {
        unsafe { accumulate::<true>(reds, greens, blues, chroma) }
    }

    /// The row walk, inlined into its callers so that it is compiled with their
    /// CPU features.
    ///
    /// SAFETY: AVX2, AVX-512F when `AVX512`, and three slices of one length.
    #[inline(always)]
    unsafe fn accumulate<const AVX512: bool>(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        chroma: &mut Chroma,
    ) {
        unsafe {
            let count = reds.len();
            if count > ROW {
                // The sums are exact, so adding a long row in pieces changes nothing.
                for start in (0..count).step_by(ROW) {
                    let end = (start + ROW).min(count);
                    accumulate::<AVX512>(
                        &reds[start..end],
                        &greens[start..end],
                        &blues[start..end],
                        chroma,
                    );
                }
                return;
            }
            let mut index = 0usize;
            // Chroma is never negative, so zero is a valid identity to start from.
            let zero = _mm256_setzero_pd();
            let mut sums = Sums {
                small: _mm256_setzero_si256(),
                small_squared: _mm256_setzero_si256(),
                sum: [zero; 2],
                upper: [zero; 2],
                lower: [zero; 2],
                maximum: _mm256_setzero_si256(),
            };
            let small = small_chromas().as_ptr();
            if AVX512 {
                index = accumulate_wide(reds, greens, blues, small, &mut sums);
            }
            while index + STEP <= count {
                let squared = squared8(
                    load8(reds.as_ptr().add(index)),
                    load8(greens.as_ptr().add(index)),
                    load8(blues.as_ptr().add(index)),
                );
                step(squared, small, &mut sums);
                index += STEP;
            }
            // Scaling by a power of two is exact, and each scaled total is a
            // whole number.
            let upper = (sum_f64(sums.upper) * (1u64 << 39) as f64) as u128;
            let lower = (sum_f64(sums.lower) * 2f64.powi(66)) as i128;
            chroma.sum +=
                (sum_f64(sums.sum) * (1u64 << 33) as f64) as u64 + sum_u64(sums.small) as u64;
            chroma.squared_sum = ((chroma.squared_sum + (upper << 27) + sum_u64(sums.small_squared))
                as i128
                + lower) as u128;
            let maximum = chroma_of_squared_4(horizontal_max(sums.maximum));
            chroma.maximum = chroma.maximum.max(maximum);
            // The remainder is shorter than one group.
            while index < count {
                let squared = squared_chroma_4(reds[index], greens[index], blues[index]);
                if squared != 0 {
                    chroma.add(chroma_of_squared_4(squared));
                }
                index += 1;
            }
        }
    }

    /// Probe the lookup for every pixel the spread test left a bit set for,
    /// a gather at a time.
    ///
    /// SAFETY: AVX2, and the 32-pixel chunks `bits` names from `base` are
    /// whole within the rows.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn probe(
        bits: u64,
        base: usize,
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        lookup: &LookupTable,
        threshold: u16,
    ) -> u32 {
        // A threshold of 256 leaves no candidates, but the byte compare can
        // only test up to 255.
        if threshold > 255 {
            return 0;
        }
        let mut hits = 0u32;
        for part in [0, 32] {
            let chunk = (bits >> part) as u32;
            if chunk != 0 {
                // SAFETY: the caller's contract.
                hits += unsafe {
                    lookup.count32_avx2(
                        reds.as_ptr().add(base + part),
                        greens.as_ptr().add(base + part),
                        blues.as_ptr().add(base + part),
                        chunk,
                    )
                };
            }
        }
        hits
    }

    /// Count one row's lookup hits, thirty-two pixels per spread test, from
    /// pixel `from` on.
    ///
    /// SAFETY: AVX2, and `reds`, `greens` and `blues` are the same length.
    #[target_feature(enable = "avx2")]
    unsafe fn row_hits_from(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        lookup: &LookupTable,
        threshold: u16,
        from: usize,
    ) -> u32 {
        unsafe {
            // 256 means "nothing can hit"; narrowing that to `u8` would
            // wrap to zero and make every pixel a candidate.
            let min_spread = _mm256_set1_epi8(threshold.min(255) as u8 as i8);
            let mut hits = 0u32;
            let count = reds.len();
            let mut index = from;
            while index + WIDE <= count {
                let red = _mm256_loadu_si256(reds.as_ptr().add(index) as *const __m256i);
                let green = _mm256_loadu_si256(greens.as_ptr().add(index) as *const __m256i);
                let blue = _mm256_loadu_si256(blues.as_ptr().add(index) as *const __m256i);
                let spread = _mm256_sub_epi8(
                    _mm256_max_epu8(_mm256_max_epu8(red, green), blue),
                    _mm256_min_epu8(_mm256_min_epu8(red, green), blue),
                );
                // `spread >= min_spread`, as an unsigned byte compare.
                let candidates = _mm256_cmpeq_epi8(_mm256_max_epu8(spread, min_spread), spread);
                let bits = _mm256_movemask_epi8(candidates) as u32 as u64;
                // Not one pixel in most groups can be a hit, which is the usual
                // answer on a page that is only nominally r,g,b.
                if bits != 0 {
                    hits += probe(bits, index, reds, greens, blues, lookup, threshold);
                }
                index += WIDE;
            }
            while index < count {
                if counts_as_hit(lookup, threshold, reds[index], greens[index], blues[index]) {
                    hits += 1;
                }
                index += 1;
            }
            hits
        }
    }

    /// Count one row's lookup hits with the AVX2 spread test.
    ///
    /// SAFETY: `reds`, `greens` and `blues` are the same length.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn row_hits_avx2(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        lookup: &LookupTable,
        threshold: u16,
    ) -> u32 {
        unsafe { row_hits_from(reds, greens, blues, lookup, threshold, 0) }
    }

    /// Count one row's lookup hits with the AVX-512 spread test: sixty-four
    /// pixels per compare, answered as a bit mask.
    ///
    /// SAFETY: `reds`, `greens` and `blues` are the same length.
    #[target_feature(enable = "avx512bw")]
    unsafe fn row_hits_avx512(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        lookup: &LookupTable,
        threshold: u16,
    ) -> u32 {
        unsafe {
            let min_spread = _mm512_set1_epi8(threshold.min(255) as u8 as i8);
            let mut hits = 0u32;
            let count = reds.len();
            let mut index = 0usize;
            while index + 64 <= count {
                let red = _mm512_loadu_si512(reds.as_ptr().add(index) as *const _);
                let green = _mm512_loadu_si512(greens.as_ptr().add(index) as *const _);
                let blue = _mm512_loadu_si512(blues.as_ptr().add(index) as *const _);
                let spread = _mm512_sub_epi8(
                    _mm512_max_epu8(_mm512_max_epu8(red, green), blue),
                    _mm512_min_epu8(_mm512_min_epu8(red, green), blue),
                );
                let bits = _mm512_cmpge_epu8_mask(spread, min_spread);
                if bits != 0 {
                    hits += probe(bits, index, reds, greens, blues, lookup, threshold);
                }
                index += 64;
            }
            // Fewer than sixty-four pixels remain: the narrower test and then
            // single pixels finish the row.
            hits + row_hits_from(reds, greens, blues, lookup, threshold, index)
        }
    }

    /// Count one row's lookup hits with the widest test this CPU has.
    ///
    /// SAFETY: `reds`, `greens` and `blues` are the same length.
    #[inline]
    pub(super) unsafe fn row_hits(
        reds: &[u8],
        greens: &[u8],
        blues: &[u8],
        lookup: &LookupTable,
        threshold: u16,
    ) -> u32 {
        // SAFETY: each kernel runs only after its feature was detected.
        unsafe {
            if is_x86_feature_detected!("avx512bw") {
                row_hits_avx512(reds, greens, blues, lookup, threshold)
            } else if is_x86_feature_detected!("avx2") {
                row_hits_avx2(reds, greens, blues, lookup, threshold)
            } else {
                super::scalar::row_hits(reds, greens, blues, lookup, threshold)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CHROMA_UNIT, MASK_HIT_CAP, chroma};
    use super::*;

    /// The integer chroma is a rewriting of the `f32` one, not an
    /// approximation of it: every reachable `(R-G, R+G-2B)` pair has to land
    /// on the same bits.
    #[test]
    fn the_integer_chroma_matches_the_float_one_everywhere() {
        let mut checked = 0usize;
        for dx in -255i32..=255 {
            for yb in -510i32..=510 {
                if (yb - dx) % 2 != 0 {
                    // No integer `r` and `g` have this sum and difference.
                    continue;
                }
                // With `b = shift`, `r + g = yb + 2*shift` and `r - g = dx`:
                // both terms are what the pair describes whatever the shift.
                let (mut red, mut green) = ((yb + dx) / 2, (yb - dx) / 2);
                let shift = (-red).max(-green).max(0);
                red += shift;
                green += shift;
                let (red, green, blue) = (red, green, shift);
                if !(0..=255).contains(&red) || !(0..=255).contains(&green) || blue > 255 {
                    continue;
                }
                let (red, green, blue) = (red as u8, green as u8, blue as u8);
                let want = chroma(red, green, blue);
                let got = chroma_of_squared_4(squared_chroma_4(red, green, blue));
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "({red}, {green}, {blue}) from dx {dx} and yb {yb}"
                );
                checked += 1;
            }
        }
        assert!(checked > 100_000, "only {checked} pairs were reachable");
    }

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

    /// One row of each kind the kernels take a different path on.
    fn rows(kind: u8, length: usize, seed: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut stream = Stream(seed);
        let mut reds = Vec::with_capacity(length);
        let mut greens = Vec::with_capacity(length);
        let mut blues = Vec::with_capacity(length);
        for index in 0..length {
            let (red, green, blue) = match kind {
                // Noise: every lane is exercised, and so is the lookup.
                0 => (stream.next(), stream.next(), stream.next()),
                // Near-gray: nothing passes the spread test, which is the path
                // a manga page spends its time on.
                1 => {
                    let grey = 100 + (index % 3) as u8;
                    (grey, grey + (index % 2) as u8, grey)
                }
                // A flat run, which is what the lookup cache would see.
                _ => (17, 17, 17),
            };
            reds.push(red);
            greens.push(green);
            blues.push(blue);
        }
        (reds, greens, blues)
    }

    /// A table that is true for a third of the first slice, so a row of noise
    /// both hits and misses.
    fn sparse_lookup() -> LookupTable {
        let table: Vec<bool> = (0..(1 << 16)).map(|index| index % 3 == 0).collect();
        LookupTable::from_bool_slice(&table, 2)
    }

    /// A table that is true for three quarters of every colour, which is what
    /// the real asset looks like (15,550,753 of 16,777,216 entries).
    fn dense_lookup() -> LookupTable {
        let table: Vec<bool> = (0..crate::lookup::MASK_ELEMENTS)
            .map(|index| index % 4 != 0)
            .collect();
        LookupTable::from_bool_slice(&table, 2)
    }

    fn lanes_of(
        row: &[u8],
        greens: &[u8],
        blues: &[u8],
        lookup: &LookupTable,
        threshold: u16,
    ) -> (Chroma, u32) {
        let mut chroma = Chroma::default();
        scalar::accumulate_row(row, greens, blues, &mut chroma);
        (
            chroma,
            scalar::row_hits(row, greens, blues, lookup, threshold),
        )
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn vector_lanes_of(
        row: &[u8],
        greens: &[u8],
        blues: &[u8],
        lookup: &LookupTable,
        threshold: u16,
    ) -> (Chroma, u32) {
        let mut chroma = Chroma::default();
        // SAFETY: NEON is part of the aarch64 baseline, and the x86 module
        // detects what its kernels need.
        unsafe {
            vector::accumulate_row(row, greens, blues, &mut chroma);
        }
        let hits = unsafe { vector::row_hits(row, greens, blues, lookup, threshold) };
        (chroma, hits)
    }

    /// The AVX2 kernels, which the dispatcher skips on an AVX-512 host.
    #[cfg(target_arch = "x86_64")]
    fn avx2_lanes_of(
        row: &[u8],
        greens: &[u8],
        blues: &[u8],
        lookup: &LookupTable,
        threshold: u16,
    ) -> Option<(Chroma, u32)> {
        if !is_x86_feature_detected!("avx2") {
            return None;
        }
        let mut chroma = Chroma::default();
        // SAFETY: AVX2 was detected and the rows are one length.
        let hits = unsafe {
            x86::accumulate_row_avx2(row, greens, blues, &mut chroma);
            x86::row_hits_avx2(row, greens, blues, lookup, threshold)
        };
        Some((chroma, hits))
    }

    /// The vector kernels have to reproduce the scalar ones bit for bit, on
    /// every row shape and every tail length.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn the_vector_kernels_match_the_scalar_ones_bit_for_bit() {
        let tables = [sparse_lookup(), dense_lookup()];
        // The thresholds cover "everything is a candidate", the real table's 5,
        // candidates that are rare in noise, the largest `u8`, and the
        // 256 that means "nothing can hit".
        let thresholds = [0u16, 2, 5, 128, 255, 256];
        for lookup in &tables {
            for length in [
                1usize, 2, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129,
                512, 513, 1000,
            ] {
                for kind in 0..3u8 {
                    let (reds, greens, blues) = rows(kind, length, 0x2468_1357_9abc_def0);
                    for threshold in thresholds {
                        let (sums, hits) = lanes_of(&reds, &greens, &blues, lookup, threshold);
                        let (vector, vector_hits) =
                            vector_lanes_of(&reds, &greens, &blues, lookup, threshold);
                        assert_eq!(vector, sums, "sums of a {length} pixel row of kind {kind}");
                        assert_eq!(
                            vector_hits, hits,
                            "hits in a {length} pixel row of kind {kind} at threshold {threshold}"
                        );
                        #[cfg(target_arch = "x86_64")]
                        if let Some(avx2) = avx2_lanes_of(&reds, &greens, &blues, lookup, threshold)
                        {
                            assert_eq!(
                                avx2,
                                (sums, hits),
                                "AVX2 on a {length} pixel row of kind {kind} at threshold {threshold}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The hit kernel stops the row walk at the cap, and the count it reports
    /// past the cap cannot change a feature.
    #[test]
    fn hits_are_capped_where_the_graph_caps_them() {
        let lookup = dense_lookup();
        let (reds, greens, blues) = rows(0, 4096, 7);
        let mut hits = 0u32;
        for index in 0..4096 {
            let threshold = lookup.min_spread();
            if counts_as_hit(&lookup, threshold, reds[index], greens[index], blues[index]) {
                hits += 1;
            }
        }
        assert!(
            hits > MASK_HIT_CAP,
            "the fixture must exceed the cap: {hits}"
        );
    }

    /// The fused sweep counts the same hits as the separate, timed hit scan,
    /// on overlapping tiles and with some tiles past the cap.
    #[test]
    fn a_fused_sweep_counts_what_the_timed_one_counts() {
        use crate::rgb::{PlaneView, RgbView};
        let (width, height) = (1100, 600);
        let mut most = 0u32;
        for (lookup, kind) in [
            (sparse_lookup(), 0u8),
            (dense_lookup(), 0),
            (dense_lookup(), 1),
        ] {
            let (reds, greens, blues) = rows(kind, width * height, 11);
            let plane = |data| PlaneView::new(data, width, width, height).unwrap();
            let rgb = RgbView::new(plane(&reds), plane(&greens), plane(&blues)).unwrap();
            let origins = super::super::tile_origins(width, height);
            let across = width.div_ceil(TILE);
            let threshold = lookup.min_spread();
            let fused = sweep_tiles(&rgb, &origins, across, &lookup, threshold, false);
            let timed = sweep_tiles(&rgb, &origins, across, &lookup, threshold, true);
            let capped = |hits: &[u32]| {
                hits.iter()
                    .map(|&h| h.min(MASK_HIT_CAP))
                    .collect::<Vec<_>>()
            };
            assert_eq!(capped(&fused.hits), capped(&timed.hits), "kind {kind}");
            most = most.max(*timed.hits.iter().max().unwrap());
            assert_eq!(fused.chromas, timed.chromas, "kind {kind}");
        }
        assert!(most >= MASK_HIT_CAP, "a fixture must reach the cap: {most}");
    }

    /// Splitting an interleaved frame a strip at a time gives the planar
    /// sweep, overlapping bands and RGBA included, and reports a gray frame.
    #[test]
    fn an_interleaved_sweep_matches_the_planar_one() {
        use crate::rgb::PlanarScratch;
        let (width, height) = (1100, 600);
        let lookup = dense_lookup();
        let threshold = lookup.min_spread();
        let origins = super::super::tile_origins(width, height);
        let across = width.div_ceil(TILE);
        for (kind, channels) in [(0u8, 3usize), (1, 4), (2, 3)] {
            let (reds, greens, blues) = rows(kind.min(1), width * height, 11);
            let pixels: Vec<u8> = (0..width * height)
                .flat_map(|index| {
                    let (r, g, b) = if kind == 2 {
                        (reds[index], reds[index], reds[index])
                    } else {
                        (reds[index], greens[index], blues[index])
                    };
                    [r, g, b, 255].into_iter().take(channels)
                })
                .collect();
            let mut planes = PlanarScratch::new();
            planes
                .adopt(&pixels, width, height, channels)
                .expect("adopt");
            let whole = sweep_tiles(
                &planes.view().expect("view"),
                &origins,
                across,
                &lookup,
                threshold,
                false,
            );
            let (strips, gray) = sweep_interleaved(
                &pixels,
                width,
                height,
                channels,
                &mut PlanarScratch::new(),
                &origins,
                across,
                &lookup,
                threshold,
            )
            .expect("strips");
            assert_eq!(gray, kind == 2, "kind {kind}");
            assert_eq!(strips.hits, whole.hits, "kind {kind}");
            assert_eq!(strips.chromas, whole.chromas, "kind {kind}");
        }
    }

    /// Every reachable chroma is a whole number of `CHROMA_UNIT`s that fits
    /// the split the vector kernels use, so the sums lose nothing.
    #[test]
    fn every_chroma_is_a_whole_number_of_units() {
        for squared in 0..crate::ogsov::HISTOGRAM_LEN as i32 {
            let value = chroma_of_squared_4(squared);
            let fixed = fixed_chroma(value);
            assert_eq!(
                fixed as f64 * CHROMA_UNIT,
                value as f64,
                "squared {squared}"
            );
            assert!(fixed <= 1 << 33, "squared {squared}");
            // The vector split: `high` the whole part of `v * 2^16`, `low` the
            // rest times `2^17`, both computed in `f32`.
            let scaled = value * 65536.0;
            let high = scaled as u32;
            let low = ((scaled - high as f32) * 131072.0) as u32;
            assert!(low < 1 << 17, "squared {squared}");
            assert_eq!(
                (u64::from(high) << 17) + u64::from(low),
                fixed,
                "squared {squared}"
            );
        }
    }

    /// The x86 kernels sum a row's small chromas in `u64` lanes, one lane per
    /// eighth of a 512-pixel row: the largest small square has to fit 64
    /// times.
    #[test]
    fn a_lane_of_small_squares_fits_a_u64() {
        let largest = u64::from(*small_chromas().iter().max().unwrap());
        assert!(largest < 1 << 29);
        assert!(u128::from(largest).pow(2) * (512 / 8) <= u128::from(u64::MAX));
        for (squared, &fixed) in small_chromas().iter().enumerate() {
            assert_eq!(
                u64::from(fixed),
                fixed_chroma(chroma_of_squared_4(squared as i32))
            );
        }
    }

    /// The sums are the exact sums of the chromas, whatever the row length.
    #[test]
    fn the_sums_are_exact() {
        let lookup = sparse_lookup();
        for length in [0usize, 1, 7, 8, 9, 16, 17, 40, 512, 513] {
            let (reds, greens, blues) = rows(0, length, 99);
            let (sums, _) = lanes_of(&reds, &greens, &blues, &lookup, lookup.min_spread());
            let values: Vec<f32> = (0..length)
                .map(|index| chroma(reds[index], greens[index], blues[index]))
                .collect();
            let want: u64 = values.iter().map(|&value| fixed_chroma(value)).sum();
            let want_squared: u128 = values
                .iter()
                .map(|&value| u128::from(fixed_chroma(value)).pow(2))
                .sum();
            assert_eq!(sums.sum, want, "sum of {length}");
            assert_eq!(sums.squared_sum, want_squared, "squared sum of {length}");
            let want_maximum = values.iter().copied().fold(0.0f32, f32::max);
            assert_eq!(
                sums.maximum.to_bits(),
                want_maximum.to_bits(),
                "maximum of {length}"
            );
        }
    }
}
