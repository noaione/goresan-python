//! The shared `(b, g, r)` colour lookup table.
//!
//! Both generations consult the same 256³ boolean table, indexed
//! `(b << 16) | (g << 8) | r`.  The generated assets store it as alternating
//! false/true run lengths; decoding it once into a 2 MiB bitset keeps lookups
//! branch-free and avoids a run search per pixel.
//!
//! `min_spread` is derived from the table rather than assumed: a pixel whose
//! `max(b,g,r) - min(b,g,r)` is below it cannot be a hit, which is what lets a
//! gray page skip the lookup entirely without changing a result.  For the two
//! verified assets it is 5.
//!
//! The pixels that do get probed are mostly near gray, and their entries are
//! spread over the whole 2 MiB bitset, a cache miss each.  A second, 128 KiB
//! copy of the bits around the gray diagonal answers them from the L2 cache;
//! it is built from the same bitset, so both give the same answer.

use crate::error::{Error, Result};

/// Number of entries in the flattened table: 256³.
pub const MASK_ELEMENTS: usize = 1 << 24;

/// `min_spread` when the table has no true entries at all.
pub const NO_ENTRIES_SPREAD: u16 = 256;

const BITS_PER_WORD: usize = 64;
const WORDS: usize = MASK_ELEMENTS / BITS_PER_WORD;

/// `r - g` and `b - g` are offset by this to index the near-gray copy, which
/// covers both within `-NEAR..NEAR`.
const NEAR: i32 = 32;
/// Entries in the near-gray copy: every green, and both differences.
const NEAR_ELEMENTS: usize = 256 * (2 * NEAR as usize) * (2 * NEAR as usize);

/// A decoded boolean lookup table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupTable {
    words: Box<[u64]>,
    /// The entries near the gray diagonal, indexed by [`near_index`].
    near: Box<[u64]>,
    true_entries: u32,
    min_spread: u16,
}

impl LookupTable {
    /// Decode alternating false/true run lengths.
    ///
    /// The runs must sum to exactly `256³`; anything else is a truncated or
    /// over-long asset and is rejected here rather than read out of bounds.
    pub fn from_runs(asset: &'static str, runs: &[u32], min_spread: u32) -> Result<Self> {
        if min_spread > NO_ENTRIES_SPREAD as u32 {
            return Err(Error::asset(
                asset,
                format!("min_spread {min_spread} is above {NO_ENTRIES_SPREAD}"),
            ));
        }
        if runs.is_empty() {
            return Err(Error::asset(asset, "the lookup has no runs"));
        }
        let mut words = vec![0u64; WORDS].into_boxed_slice();
        let mut position = 0usize;
        let mut true_entries = 0u32;
        for (index, &length) in runs.iter().enumerate() {
            let length = length as usize;
            let end = position
                .checked_add(length)
                .ok_or_else(|| Error::asset(asset, "run lengths overflow the table"))?;
            if end > MASK_ELEMENTS {
                return Err(Error::asset(
                    asset,
                    format!("run lengths exceed 256^3 at run {index} (offset {position})"),
                ));
            }
            if index % 2 == 1 {
                set_bit_range(&mut words, position, end);
                true_entries += length as u32;
            }
            position = end;
        }
        if position != MASK_ELEMENTS {
            return Err(Error::asset(
                asset,
                format!("run lengths cover {position} entries, expected {MASK_ELEMENTS}"),
            ));
        }
        Ok(LookupTable {
            near: near_copy(&words),
            words,
            true_entries,
            min_spread: min_spread as u16,
        })
    }

    /// Build a table directly from bytes, one entry per colour triple.
    ///
    /// Only the tests and the exporter round-trip check need this; the runtime
    /// path always decodes the run-length asset.
    pub fn from_bool_slice(values: &[bool], min_spread: u16) -> Self {
        let mut words = vec![0u64; WORDS].into_boxed_slice();
        let mut true_entries = 0u32;
        for (index, &value) in values.iter().enumerate() {
            if value {
                words[index / BITS_PER_WORD] |= 1 << (index % BITS_PER_WORD);
                true_entries += 1;
            }
        }
        LookupTable {
            near: near_copy(&words),
            words,
            true_entries,
            min_spread,
        }
    }

    /// Whether this colour triple is in the table.
    #[inline]
    pub fn contains(&self, blue: u8, green: u8, red: u8) -> bool {
        if let Some(index) = near_index(blue, green, red) {
            return bit(&self.near, index);
        }
        let index = ((blue as usize) << 16) | ((green as usize) << 8) | red as usize;
        bit(&self.words, index)
    }

    /// The smallest channel spread any true entry has.
    #[inline]
    pub fn min_spread(&self) -> u16 {
        self.min_spread
    }

    /// The spread a pixel must reach to be worth looking up.
    ///
    /// `full_frame` drops the threshold to zero, so every pixel of the frame is
    /// probed rather than only the ones that could be.  The pixels it adds can
    /// never be hits — the threshold is the smallest spread any true entry has —
    /// so the answer is the same and the work is strictly more.  It exists so
    /// that claim can be checked on real frames.
    #[inline]
    pub fn spread_threshold(&self, full_frame: bool) -> u16 {
        if full_frame { 0 } else { self.min_spread }
    }

    /// How many colour triples are true.
    #[inline]
    pub fn true_entries(&self) -> u32 {
        self.true_entries
    }

    /// Bytes per entry in memory, for the diagnostics and benchmarks.
    pub fn resident_bytes(&self) -> usize {
        (self.words.len() + self.near.len()) * std::mem::size_of::<u64>()
    }

    /// Whether two decoded tables are bit-identical.
    ///
    /// The runtime can share one allocation when the decoded tables pass this
    /// check.
    pub fn same_content(&self, other: &LookupTable) -> bool {
        self.min_spread == other.min_spread
            && self.true_entries == other.true_entries
            && self.words == other.words
    }

    /// The entry at a flat index, for round-trip checks.
    pub fn get_index(&self, index: usize) -> bool {
        bit(&self.words, index)
    }

    /// The raw bitset words, for diagnostics and round-trip checks.
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }
}

#[cfg(target_arch = "x86_64")]
impl LookupTable {
    /// How many of the thirty-two pixels at `red`, `green` and `blue` whose
    /// bit is set in `candidates` are in the table.
    ///
    /// The probes are AVX2 gathers, eight pixels at a time: a near-gray pixel
    /// reads the small copy and only the others the full bitset.  Both are
    /// read as little-endian `u32` words, which number their bits the way the
    /// `u64` words do.
    ///
    /// # Safety
    ///
    /// The CPU has AVX2, and thirty-two bytes are readable at each pointer.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn count32_avx2(
        &self,
        red: *const u8,
        green: *const u8,
        blue: *const u8,
        candidates: u32,
    ) -> u32 {
        use std::arch::x86_64::*;
        unsafe {
            let zero = _mm256_setzero_si256();
            let lane_bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let mut hits = 0u32;
            for part in 0..4 {
                let bits = (candidates >> (part * 8)) & 0xff;
                if bits == 0 {
                    continue;
                }
                let load = |channel: *const u8| {
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64(channel.add(part * 8) as *const __m128i))
                };
                let (r, g, b) = (load(red), load(green), load(blue));
                let wanted = _mm256_cmpeq_epi32(
                    _mm256_and_si256(_mm256_set1_epi32(bits as i32), lane_bits),
                    lane_bits,
                );
                let span = _mm256_set1_epi32(NEAR);
                let red_offset = _mm256_add_epi32(_mm256_sub_epi32(r, g), span);
                let blue_offset = _mm256_add_epi32(_mm256_sub_epi32(b, g), span);
                // Both offsets in `0..2 * NEAR`: a negative one has its high
                // bits set.
                let near = _mm256_cmpeq_epi32(
                    _mm256_and_si256(
                        _mm256_or_si256(red_offset, blue_offset),
                        _mm256_set1_epi32(!(2 * NEAR - 1)),
                    ),
                    zero,
                );
                let mut index = _mm256_or_si256(
                    _mm256_or_si256(
                        _mm256_slli_epi32::<12>(g),
                        _mm256_slli_epi32::<6>(red_offset),
                    ),
                    blue_offset,
                );
                // Masked-off lanes are not read, so their indices may be
                // anything.
                let near_wanted = _mm256_and_si256(wanted, near);
                let mut words = _mm256_mask_i32gather_epi32::<4>(
                    zero,
                    self.near.as_ptr() as *const i32,
                    _mm256_srli_epi32::<5>(index),
                    near_wanted,
                );
                let far_wanted = _mm256_andnot_si256(near, wanted);
                if _mm256_movemask_epi8(far_wanted) != 0 {
                    let full = _mm256_or_si256(
                        _mm256_or_si256(_mm256_slli_epi32::<16>(b), _mm256_slli_epi32::<8>(g)),
                        r,
                    );
                    words = _mm256_mask_i32gather_epi32::<4>(
                        words,
                        self.words.as_ptr() as *const i32,
                        _mm256_srli_epi32::<5>(full),
                        far_wanted,
                    );
                    index = _mm256_blendv_epi8(index, full, far_wanted);
                }
                let found =
                    _mm256_srlv_epi32(words, _mm256_and_si256(index, _mm256_set1_epi32(31)));
                let found = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32::<31>(found)));
                hits += (found as u32 & bits).count_ones();
            }
            hits
        }
    }
}

#[inline]
fn bit(words: &[u64], index: usize) -> bool {
    (words[index / BITS_PER_WORD] >> (index % BITS_PER_WORD)) & 1 == 1
}

/// Where a colour sits in the near-gray copy, if `r - g` and `b - g` are both
/// within `-NEAR..NEAR`.
#[inline]
fn near_index(blue: u8, green: u8, red: u8) -> Option<usize> {
    let red_offset = (red as i32 - green as i32 + NEAR) as u32;
    let blue_offset = (blue as i32 - green as i32 + NEAR) as u32;
    let span = 2 * NEAR as u32;
    // A negative offset wraps to a large `u32`, so one test covers both ends.
    (red_offset < span && blue_offset < span)
        .then_some(((green as usize) << 12) | ((red_offset as usize) << 6) | blue_offset as usize)
}

/// The near-gray copy of a full bitset.  Entries whose red or blue would fall
/// outside `0..=255` stay false and are never read.
fn near_copy(words: &[u64]) -> Box<[u64]> {
    let mut near = vec![0u64; NEAR_ELEMENTS / BITS_PER_WORD].into_boxed_slice();
    for green in 0..=255u8 {
        for red in green.saturating_sub(NEAR as u8)..=green.saturating_add(NEAR as u8 - 1) {
            for blue in green.saturating_sub(NEAR as u8)..=green.saturating_add(NEAR as u8 - 1) {
                let index = ((blue as usize) << 16) | ((green as usize) << 8) | red as usize;
                if bit(words, index) {
                    let near_at = near_index(blue, green, red).expect("within the near span");
                    near[near_at / BITS_PER_WORD] |= 1 << (near_at % BITS_PER_WORD);
                }
            }
        }
    }
    near
}

/// Set every bit in `[start, end)` of a bitset.
fn set_bit_range(words: &mut [u64], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let first = start / BITS_PER_WORD;
    let last = (end - 1) / BITS_PER_WORD;
    if first == last {
        let low = start % BITS_PER_WORD;
        let high = (end - 1) % BITS_PER_WORD;
        words[first] |= (!0u64 << low) & (!0u64 >> (BITS_PER_WORD - 1 - high));
        return;
    }
    words[first] |= !0u64 << (start % BITS_PER_WORD);
    for word in &mut words[first + 1..last] {
        *word = !0u64;
    }
    words[last] |= !0u64 >> (BITS_PER_WORD - 1 - ((end - 1) % BITS_PER_WORD));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_ranges_are_inclusive_at_both_ends() {
        let mut words = [0u64; 3];
        set_bit_range(&mut words, 0, 1);
        assert_eq!(words[0], 1);
        set_bit_range(&mut words, 63, 64);
        assert_eq!(words[0], 1 | (1 << 63));
        set_bit_range(&mut words, 64, 130);
        assert_eq!(words[1], !0u64);
        assert_eq!(words[2], 0b11);
    }

    #[test]
    fn runs_round_trip_through_a_bitset() {
        // A tiny synthetic table: only (b=0, g=0, r=1) and the last entry.
        let mut values = vec![false; MASK_ELEMENTS];
        values[1] = true;
        values[MASK_ELEMENTS - 1] = true;
        let table = LookupTable::from_bool_slice(&values, 1);
        assert!(table.contains(0, 0, 1));
        assert!(table.contains(255, 255, 255));
        assert!(!table.contains(0, 0, 0));
        assert_eq!(table.true_entries(), 2);
        assert!(table.get_index(1));
    }

    /// Every colour answers the same through the near-gray copy as through
    /// the full bitset, including the edges of the copy's span.
    #[test]
    fn the_near_gray_copy_agrees_with_the_full_table() {
        let values: Vec<bool> = (0..MASK_ELEMENTS)
            .map(|index| (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 61 < 5)
            .collect();
        let table = LookupTable::from_bool_slice(&values, 0);
        let mut near = 0usize;
        for blue in 0..=255u8 {
            for green in 0..=255u8 {
                for red in 0..=255u8 {
                    let index = ((blue as usize) << 16) | ((green as usize) << 8) | red as usize;
                    near += near_index(blue, green, red).is_some() as usize;
                    assert_eq!(
                        table.contains(blue, green, red),
                        values[index],
                        "{blue} {green} {red}"
                    );
                }
            }
        }
        assert!(near > 0 && near < MASK_ELEMENTS);
    }

    /// The gathered probe counts what the scalar one does, near the gray
    /// diagonal, far from it and at the edges of the near-gray span.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_gathered_probe_matches_contains() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let values: Vec<bool> = (0..MASK_ELEMENTS)
            .map(|index| (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 61 < 5)
            .collect();
        let table = LookupTable::from_bool_slice(&values, 0);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..20_000 {
            let mut channels = [[0u8; 32]; 3];
            for pixel in 0..32 {
                let base = next() as u8;
                // Half the rounds stay within the near span, or just past it.
                let wobble = |value: u64| {
                    if round % 2 == 0 {
                        base.wrapping_add((value % 70) as u8).wrapping_sub(35)
                    } else {
                        value as u8
                    }
                };
                channels[0][pixel] = wobble(next() >> 8);
                channels[1][pixel] = base;
                channels[2][pixel] = wobble(next() >> 16);
            }
            let candidates = next() as u32 | if round % 3 == 0 { u32::MAX } else { 0 };
            let want = (0..32)
                .filter(|&pixel| candidates >> pixel & 1 == 1)
                .filter(|&pixel| {
                    table.contains(channels[2][pixel], channels[1][pixel], channels[0][pixel])
                })
                .count() as u32;
            // SAFETY: AVX2 was detected and each channel holds 32 bytes.
            let got = unsafe {
                table.count32_avx2(
                    channels[0].as_ptr(),
                    channels[1].as_ptr(),
                    channels[2].as_ptr(),
                    candidates,
                )
            };
            assert_eq!(got, want, "round {round}");
        }
    }

    #[test]
    fn run_lengths_must_cover_the_whole_table() {
        let error = LookupTable::from_runs("test.bin", &[10, 20], 5).expect_err("must reject");
        assert!(matches!(error, Error::Asset { .. }));
    }

    #[test]
    fn run_lengths_may_not_overflow() {
        let error = LookupTable::from_runs("test.bin", &[0, u32::MAX, u32::MAX], 5)
            .expect_err("must reject");
        assert!(matches!(error, Error::Asset { .. }));
    }

    #[test]
    fn an_impossible_min_spread_is_rejected() {
        let error = LookupTable::from_runs("test.bin", &[MASK_ELEMENTS as u32], 300)
            .expect_err("must reject");
        assert!(matches!(error, Error::Asset { .. }));
    }
}
