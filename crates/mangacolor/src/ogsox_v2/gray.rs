//! Pixel checks that keep noise and paper tint from reading as colour.
//!
//! OGSOX v2 is sensitive enough to score JPEG chroma rounding and yellowed
//! paper as colour, so its verdict is bracketed by these two.  Both take
//! interleaved pixels of three or four channels and ignore alpha.

use mangafilters::luma::luma;

/// Side of the blocks whose average cast is checked.
const BLOCK: usize = 16;
/// Every fourth pixel of every fourth row estimates the tint.
const SAMPLE_STEP: usize = 4;
/// Luma is split into this many bins, each with its own tint.
const BINS: usize = 16;
/// The strongest median cast a tint may have in an occupied bin.
const TINT_MAX: i32 = 16;
/// How far a block's average may sit from the tint.
const TINT_BLOCK_MAX: i32 = 10;
/// How far a single pixel may sit from the tint.
const TINT_PIXEL_MAX: i32 = 64;
/// A cast this strong over neutral black is a printed colour, not aged paper.
const TINT_DESIGNED_MIN: i32 = 8;
/// The largest cast that still counts as neutral black.
const TINT_NEUTRAL_BLACK: i32 = 1;

/// Red and blue relative to green.
#[inline]
fn cast(pixel: &[u8]) -> [i32; 2] {
    let green = i32::from(pixel[1]);
    [i32::from(pixel[0]) - green, i32::from(pixel[2]) - green]
}

#[inline]
fn luma_bin(pixel: &[u8]) -> usize {
    usize::from(luma(pixel[0], pixel[1], pixel[2])) / (256 / BINS)
}

/// Whether at most `max_stray` pixels have red or blue further than
/// `max_delta` from green.
pub fn is_low_chroma(pixels: &[u8], channels: usize, max_delta: u8, max_stray: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        // SAFETY: NEON is part of the aarch64 baseline and the function checks
        // remaining chunk lengths before every load.
        return unsafe { is_low_chroma_neon(pixels, channels, max_delta, max_stray) };
    }
    is_low_chroma_scalar(pixels, channels, max_delta, max_stray)
}

fn is_low_chroma_scalar(pixels: &[u8], channels: usize, max_delta: u8, max_stray: usize) -> bool {
    pixels
        .chunks_exact(channels)
        .filter(|pixel| {
            pixel[0].abs_diff(pixel[1]) > max_delta || pixel[2].abs_diff(pixel[1]) > max_delta
        })
        .nth(max_stray)
        .is_none()
}

#[cfg(target_arch = "aarch64")]
unsafe fn is_low_chroma_neon(
    pixels: &[u8],
    channels: usize,
    max_delta: u8,
    max_stray: usize,
) -> bool {
    use std::arch::aarch64::*;

    // Process 16 pixels per iteration; only count lanes when a violation occurs.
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

/// Whether the page is gray art under one smooth tint, such as yellowed paper.
///
/// The tint is the median cast per luma bin.  Every pixel and every 16x16
/// block has to stay close to it.  Pixels beyond the last whole block are not
/// checked, and a page smaller than one block is never a tinted gray.
pub fn is_tinted_gray(pixels: &[u8], width: usize, height: usize, channels: usize) -> bool {
    let (w, h) = (width / BLOCK * BLOCK, height / BLOCK * BLOCK);
    if w == 0 || h == 0 {
        return false;
    }
    let pixel = |x: usize, y: usize| &pixels[(y * width + x) * channels..][..3];

    let mut counts = [[[0u32; 511]; BINS]; 2];
    let mut totals = [0u32; BINS];
    for y in (0..h).step_by(SAMPLE_STEP) {
        for x in (0..w).step_by(SAMPLE_STEP) {
            let pixel = pixel(x, y);
            let bin = luma_bin(pixel);
            totals[bin] += 1;
            for (counts, cast) in counts.iter_mut().zip(cast(pixel)) {
                counts[bin][(cast + 255) as usize] += 1;
            }
        }
    }
    let samples: u32 = totals.iter().sum();

    let mut tint = [[0i32; BINS]; 2];
    for (counts, tint) in counts.iter().zip(&mut tint) {
        let mut medians = Vec::with_capacity(BINS);
        for (bin, &total) in totals.iter().enumerate().filter(|&(_, &total)| total > 0) {
            let mut seen = 0;
            let middle = counts[bin].iter().position(|&count| {
                seen += count;
                seen >= total.div_ceil(2)
            });
            let median = middle.map_or(0, |index| index as i32 - 255);
            if total > samples / 5000 && median.abs() > TINT_MAX {
                return false;
            }
            medians.push((bin, median));
        }
        for (bin, tint) in tint.iter_mut().enumerate() {
            *tint = interpolate(&medians, bin);
        }
    }

    // Bins holding at least 1% of the page.
    let mut regions = (0..BINS)
        .filter(|&bin| totals[bin] >= samples / 100)
        .map(|bin| tint[0][bin].abs().max(tint[1][bin].abs()));
    if let Some(black) = regions.next() {
        let strongest = regions.fold(black, i32::max);
        if strongest >= TINT_DESIGNED_MIN && black <= TINT_NEUTRAL_BLACK {
            return false;
        }
    }

    let block_limit = TINT_BLOCK_MAX * (BLOCK * BLOCK) as i32;
    for block_y in (0..h).step_by(BLOCK) {
        for block_x in (0..w).step_by(BLOCK) {
            let mut sums = [0i32; 2];
            for y in block_y..block_y + BLOCK {
                for x in block_x..block_x + BLOCK {
                    let pixel = pixel(x, y);
                    let bin = luma_bin(pixel);
                    let cast = cast(pixel);
                    for side in 0..2 {
                        let offset = cast[side] - tint[side][bin];
                        if offset.abs() > TINT_PIXEL_MAX {
                            return false;
                        }
                        sums[side] += offset;
                    }
                }
            }
            if sums.iter().any(|sum| sum.abs() > block_limit) {
                return false;
            }
        }
    }
    true
}

/// The cast at `bin`, linear between the occupied bins and flat outside them.
fn interpolate(medians: &[(usize, i32)], bin: usize) -> i32 {
    let next = medians.partition_point(|&(occupied, _)| occupied < bin);
    match (next.checked_sub(1).map(|i| medians[i]), medians.get(next)) {
        (Some((x0, y0)), Some(&(x1, y1))) => {
            let position = (bin - x0) as f64 / (x1 - x0) as f64;
            (f64::from(y0) + f64::from(y1 - y0) * position).round_ties_even() as i32
        }
        (Some((_, edge)), None) | (None, Some(&(_, edge))) => edge,
        (None, None) => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ink over the top half, paper below, with an unused alpha channel.
    fn page(ink: [u8; 3], paper: [u8; 3]) -> Vec<u8> {
        (0..64 * 64)
            .flat_map(|i| {
                let [r, g, b] = if i < 64 * 32 { ink } else { paper };
                [r, g, b, 77]
            })
            .collect()
    }

    #[test]
    fn low_chroma_allows_only_the_given_strays() {
        let mut pixels = [183, 180, 178].repeat(64);
        assert!(is_low_chroma(&pixels, 3, 8, 4));
        for index in 0..4 {
            pixels[index * 3] = 189;
        }
        assert!(is_low_chroma(&pixels, 3, 8, 4));
        pixels[4 * 3] = 189;
        assert!(!is_low_chroma(&pixels, 3, 8, 4));
    }

    #[test]
    fn low_chroma_matches_scalar_across_lengths_and_channels() {
        for channels in [3usize, 4] {
            for count in [0usize, 1, 15, 16, 17, 31, 32, 33, 50] {
                let mut pixels = vec![120u8; count * channels];
                for i in (0..count).step_by(7) {
                    pixels[i * channels] = 135;
                    if channels == 4 {
                        pixels[i * channels + 3] = 255;
                    }
                }
                for max_delta in [0u8, 8, 14, 15, 255] {
                    for max_stray in [0usize, 1, 2, 4, 8] {
                        assert_eq!(
                            is_low_chroma(&pixels, channels, max_delta, max_stray),
                            is_low_chroma_scalar(&pixels, channels, max_delta, max_stray),
                            "ch={channels} count={count} delta={max_delta} stray={max_stray}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn aged_paper_is_gray_but_printed_colour_is_not() {
        let tinted = |ink, paper| is_tinted_gray(&page(ink, paper), 64, 64, 4);
        assert!(tinted([28, 24, 20], [242, 236, 224]));
        // Neutral ink on a strong cast was printed that way.
        assert!(!tinted([16, 16, 16], [242, 232, 222]));
        // The cast itself is too strong.
        assert!(!tinted([28, 24, 20], [242, 224, 198]));
    }

    #[test]
    fn a_spot_of_colour_breaks_the_tint() {
        let mut pixels = page([28, 24, 20], [242, 236, 224]);
        assert!(is_tinted_gray(&pixels, 64, 64, 4));
        // Off the sampling grid, so only the full pass can see it.
        pixels[(41 * 64 + 41) * 4..][..3].copy_from_slice(&[230, 20, 20]);
        assert!(!is_tinted_gray(&pixels, 64, 64, 4));
    }

    #[test]
    fn a_page_smaller_than_a_block_is_never_tinted() {
        assert!(!is_tinted_gray(&[242, 236, 224].repeat(15 * 64), 15, 64, 3));
    }
}
