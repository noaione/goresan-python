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
/// How far a block's summed cast may sit from the tint: ten steps per pixel.
pub(super) const TINT_BLOCK_LIMIT: i32 = 10 * (BLOCK * BLOCK) as i32;
/// How far a single pixel may sit from the tint.
pub(super) const TINT_PIXEL_MAX: i32 = 64;
/// A cast this strong over neutral black is a printed colour, not aged paper.
const TINT_DESIGNED_MIN: i32 = 8;
/// The largest cast that still counts as neutral black.
const TINT_NEUTRAL_BLACK: i32 = 1;
/// Casts this strong in both directions are two inks, not one tint.
const TINT_SPLIT_TONE_MIN: i32 = 3;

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
    super::simd::is_low_chroma(pixels, channels, max_delta, max_stray)
}

pub(super) fn is_low_chroma_scalar(
    pixels: &[u8],
    channels: usize,
    max_delta: u8,
    max_stray: usize,
) -> bool {
    pixels
        .chunks_exact(channels)
        .filter(|pixel| {
            pixel[0].abs_diff(pixel[1]) > max_delta || pixel[2].abs_diff(pixel[1]) > max_delta
        })
        .nth(max_stray)
        .is_none()
}

/// Whether the page is gray art under one smooth tint, such as yellowed paper.
///
/// The tint is the median cast per luma bin.  Every pixel and every 16x16
/// block has to stay close to it, and blocks at the right and bottom edge
/// overlap the others if the page is not a whole number of them.  A page smaller
/// than one block is never a tinted gray.
pub fn is_tinted_gray(pixels: &[u8], width: usize, height: usize, channels: usize) -> bool {
    let (w, h) = (width / BLOCK * BLOCK, height / BLOCK * BLOCK);
    if w == 0 || h == 0 {
        return false;
    }
    let pixel = |x: usize, y: usize| &pixels[(y * width + x) * channels..][..3];

    let mut counts = [[[0u32; 511]; BINS]; 2];
    for y in (0..h).step_by(SAMPLE_STEP) {
        for x in (0..w).step_by(SAMPLE_STEP) {
            let pixel = pixel(x, y);
            let bin = luma_bin(pixel);
            for (counts, cast) in counts.iter_mut().zip(cast(pixel)) {
                counts[bin][(cast + 255) as usize] += 1;
            }
        }
    }
    let totals = counts[0].map(|casts| casts.iter().sum::<u32>());
    let samples: u32 = totals.iter().sum();

    let mut tint = [[0i32; BINS]; 2];
    for (counts, tint) in counts.iter().zip(&mut tint) {
        let mut medians = Vec::with_capacity(BINS);
        let (mut least, mut most) = (0, 0);
        for (bin, &total) in totals.iter().enumerate().filter(|&(_, &total)| total > 0) {
            let mut seen = 0;
            let middle = counts[bin].iter().position(|&count| {
                seen += count;
                seen >= total.div_ceil(2)
            });
            let median = middle.map_or(0, |index| index as i32 - 255);
            let rare = total <= samples / 5000;
            if median.abs() > TINT_MAX {
                if rare {
                    // A small spot of colour must not become the tint it is
                    // compared with.
                    continue;
                }
                return false;
            }
            if !rare {
                (least, most) = (least.min(median), most.max(median));
            }
            medians.push((bin, median));
        }
        if medians.is_empty() || (least <= -TINT_SPLIT_TONE_MIN && most >= TINT_SPLIT_TONE_MIN) {
            return false;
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

    let matches = |pixels: &[u8], width: usize| {
        let check = |from: usize, height: usize| {
            let rows = &pixels[from * width * channels..];
            super::simd::blocks_match_tint(rows, width, height, channels, &tint)
        };
        check(0, height) && (h == height || check(height - BLOCK, BLOCK))
    };
    matches(pixels, width)
        && (w == width || {
            let edge: Vec<u8> = pixels[..width * height * channels]
                .chunks_exact(width * channels)
                .flat_map(|row| &row[(width - BLOCK) * channels..])
                .copied()
                .collect();
            matches(&edge, BLOCK)
        })
}

pub(super) fn blocks_match_tint_scalar(
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    tint: &[[i32; BINS]; 2],
) -> bool {
    let mut sums = vec![[0i32; 2]; width / BLOCK];
    for rows in pixels[..width * height * channels].chunks_exact(width * channels * BLOCK) {
        sums.fill([0; 2]);
        for row in rows.chunks_exact(width * channels) {
            for (sums, block) in sums.iter_mut().zip(row.chunks_exact(BLOCK * channels)) {
                for pixel in block.chunks_exact(channels) {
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
        }
        if sums
            .as_flattened()
            .iter()
            .any(|sum| sum.abs() > TINT_BLOCK_LIMIT)
        {
            return false;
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
    fn a_rare_spot_of_colour_is_not_its_own_tint() {
        let (width, height) = (1024, 1024);
        let mut pixels = [[10; 3], [250; 3]]
            .map(|ink| ink.repeat(width * height / 2))
            .concat();
        assert!(is_tinted_gray(&pixels, width, height, 3));
        for y in 100..112 {
            for x in 100..112 {
                pixels[(y * width + x) * 3..][..3].copy_from_slice(&[200, 30, 30]);
            }
        }
        assert!(!is_tinted_gray(&pixels, width, height, 3));
    }

    #[test]
    fn colour_beyond_the_last_whole_block_breaks_the_tint() {
        let (width, height) = (37, 35);
        for channels in [3, 4] {
            let gray = vec![180u8; width * height * channels];
            assert!(is_tinted_gray(&gray, width, height, channels));
            for (x, y) in [(36, 5), (5, 34), (36, 34)] {
                let mut pixels = gray.clone();
                pixels[(y * width + x) * channels..][..3].copy_from_slice(&[240, 20, 20]);
                assert!(!is_tinted_gray(&pixels, width, height, channels), "{x} {y}");
            }
        }
    }

    #[test]
    fn two_tones_are_not_one_tint() {
        let tinted = |ink, paper| is_tinted_gray(&page(ink, paper), 64, 64, 4);
        // Blue below green in the ink and above it in the paper.
        assert!(!tinted([42, 40, 37], [198, 200, 203]));
        assert!(tinted([42, 40, 38], [198, 200, 202]));
        // One cast that fades out, warm or cool.
        assert!(tinted([50, 40, 38], [240, 240, 240]));
        assert!(tinted([30, 40, 40], [240, 240, 240]));
    }

    #[test]
    fn tint_check_matches_scalar_around_both_limits() {
        // Every bin has its own tint, so a wrong bin shows as a wrong offset.
        let tint: [[i32; BINS]; 2] = [
            std::array::from_fn(|bin| bin as i32 - 4),
            std::array::from_fn(|bin| 3 - 2 * bin as i32),
        ];
        // Too wide for the vector tables, so this one runs the fallback.
        let mut rare = tint;
        rare[0][15] = 200;
        // So alike that most blocks are settled without their pixels' bins.
        let narrow: [[i32; BINS]; 2] = [
            std::array::from_fn(|bin| bin as i32 / 2),
            std::array::from_fn(|bin| 3 - bin as i32 / 3),
        ];
        let (width, height) = (53, 37);
        for (channels, tint) in [(3, tint), (4, tint), (3, rare), (3, narrow), (4, narrow)] {
            let page: Vec<u8> = (0..width * height)
                .flat_map(|i| {
                    let g = (30 + i * 7 % 190) as i32;
                    let pixel = |bin: usize| [g + tint[0][bin], g, g + tint[1][bin], 99];
                    let pixel = (0..BINS)
                        .map(|bin| (bin, pixel(bin).map(|value| value as u8)))
                        .find(|(bin, pixel)| luma_bin(pixel) == *bin)
                        .map_or([g as u8, g as u8, g as u8, 99], |(_, pixel)| pixel);
                    pixel.into_iter().take(channels)
                })
                .collect();
            let check = |page: &[u8]| {
                let expected = blocks_match_tint_scalar(page, width, height, channels, &tint);
                let got =
                    super::super::simd::blocks_match_tint(page, width, height, channels, &tint);
                assert_eq!(got, expected, "channels={channels}");
                got
            };
            assert!(check(&page));

            let mut verdicts = [0; 2];
            // One pixel around `TINT_PIXEL_MAX`; the last two are outside the
            // whole blocks and never checked.
            for (x, y) in [(0, 0), (15, 15), (16, 3), (47, 31), (48, 0), (0, 32)] {
                for side in [0, 2] {
                    for step in (60..70).chain(187..197) {
                        let mut page = page.clone();
                        let value = &mut page[(y * width + x) * channels + side];
                        *value = value.wrapping_add(step);
                        verdicts[usize::from(check(&page))] += 1;
                    }
                }
            }
            assert!(verdicts.iter().all(|&count| count > 0), "{verdicts:?}");
            // One block around `TINT_BLOCK_LIMIT`.
            verdicts = [0; 2];
            for step in 0..48u8 {
                let mut page = page.clone();
                for i in 0..BLOCK * BLOCK {
                    let at = ((16 + i / BLOCK) * width + 32 + i % BLOCK) * channels;
                    page[at + 2] = match step.checked_sub(24) {
                        Some(step) => page[at + 2].saturating_sub(step),
                        None => page[at + 2].saturating_add(step),
                    };
                }
                verdicts[usize::from(check(&page))] += 1;
            }
            assert!(verdicts.iter().all(|&count| count > 0), "{verdicts:?}");
        }
    }

    #[test]
    fn a_page_smaller_than_a_block_is_never_tinted() {
        assert!(!is_tinted_gray(&[242, 236, 224].repeat(15 * 64), 15, 64, 3));
    }
}
