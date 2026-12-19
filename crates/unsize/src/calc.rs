use crate::{
    bits::{count_inversions, transpose_bits, words_for},
    common::{Error, Job, per_thread, run_jobs},
    dct::{dct_rows, dct_rows_centered, dct_rows_signs, make_executor, transpose_plane},
};

pub trait Algorithm {
    const NAME: &str;

    fn default_threshold(self) -> f32;

    fn run(
        pixels: &[f32],
        width: usize,
        height: usize,
        range: usize,
        threads: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), Error>;
}

/// transposes `src` (rows of `width`) into `dst` (rows of `height`), with a
/// band of output rows per job.
fn transpose_bands(
    src: &[f32],
    dst: &mut [f32],
    width: usize,
    height: usize,
    threads: usize,
) -> Result<(), Error> {
    if threads <= 1 {
        transpose_plane(src, width, height, dst);
        return Ok(());
    }
    // columns become rows: dst[x * height + y]. each thread takes a band of
    // output rows, which is a band of input columns. the transpose wants an
    // exactly sized input, so the band is copied out first.
    let per = per_thread(width, threads);
    let jobs = dst
        .chunks_mut(per * height)
        .enumerate()
        .map(|(i, piece)| -> Job<'_> {
            Box::new(move || {
                let (x0, cols) = (i * per, piece.len() / height);
                let mut strip = Vec::with_capacity(cols * height);
                for row in src.chunks_exact(width) {
                    strip.extend_from_slice(&row[x0..x0 + cols]);
                }
                transpose_plane(&strip, cols, height, piece);
                Ok(())
            })
        })
        .collect();
    run_jobs(jobs, threads)
}

/// counts coefficients on either side of the candidate with opposite signs.
/// inversion counts per candidate for widths and heights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignCounts;

impl SignCounts {
    /// 2-D DCT-II sign planes of the image: `width` rows of `height` bits.
    fn planes(
        pixels: &[f32],
        width: usize,
        height: usize,
        threads: usize,
    ) -> Result<(Vec<u64>, Vec<u64>), Error> {
        let exec_w = make_executor(width)?;
        let exec_h = make_executor(height)?;

        // rows of `width`, transformed along x
        // zeroed lazily, so the pages are first touched by the worker threads
        let mut a = vec![0.0f32; pixels.len()];
        dct_rows_centered(pixels, &mut a, width, &exec_w, threads)?;

        let mut b = vec![0.0f32; a.len()];
        transpose_bands(&a, &mut b, width, height, threads)?;

        // transform along y, then keep only the signs
        let words = words_for(height);
        let mut pos = vec![0u64; width * words];
        let mut neg = vec![0u64; width * words];
        dct_rows_signs(&mut b, height, &exec_h, &mut pos, &mut neg, words, threads)?;
        Ok((pos, neg))
    }

    /// counts inversions for candidates `range..rows - range` over sign planes
    /// of `rows` rows of `words` words.
    fn analyse(
        pos: &[u64],
        neg: &[u64],
        rows: usize,
        words: usize,
        range: usize,
        threads: usize,
    ) -> Vec<u32> {
        let n = rows.saturating_sub(range.saturating_mul(2));
        let mut counts = vec![0u32; n];
        if n == 0 {
            return counts;
        }
        fn row(plane: &[u64], r: usize, words: usize) -> &[u64] {
            &plane[r * words..(r + 1) * words]
        }
        let fill = |first: usize, piece: &mut [u32]| {
            for (i, slot) in piece.iter_mut().enumerate() {
                let c = range + first + i;
                *slot = (1..=range)
                    .map(|j| {
                        let (lo, hi) = (c - j, c + j);
                        count_inversions(
                            row(pos, lo, words),
                            row(neg, lo, words),
                            row(pos, hi, words),
                            row(neg, hi, words),
                        )
                    })
                    .sum();
            }
        };
        // the work is a few hundred thousand word operations on a page: only
        // worth threads for much bigger planes
        let threads = if n * range * words < 1 << 20 {
            1
        } else {
            threads
        };
        let per = per_thread(n, threads);
        let fill = &fill;
        let jobs = counts
            .chunks_mut(per)
            .enumerate()
            .map(|(i, piece)| -> Job<'_> {
                Box::new(move || {
                    fill(i * per, piece);
                    Ok(())
                })
            })
            .collect();
        run_jobs(jobs, threads).expect("analysis cannot fail");
        counts
    }
}

impl Algorithm for SignCounts {
    const NAME: &str = "sign";

    fn default_threshold(self) -> f32 {
        0.55
    }

    fn run(
        pixels: &[f32],
        width: usize,
        height: usize,
        range: usize,
        threads: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), Error> {
        let (pos, neg) = SignCounts::planes(pixels, width, height, threads)?;
        // the signs of the same coefficients seen the other way round
        let pos_t = transpose_bits(&pos, width, height);
        let neg_t = transpose_bits(&neg, width, height);
        let widths = SignCounts::analyse(&pos, &neg, width, words_for(height), range, threads);
        let heights = SignCounts::analyse(&pos_t, &neg_t, height, words_for(width), range, threads);

        Ok((widths, heights))
    }
}

/// counts coefficients on either side of the candidate whose signs differ and
/// whose magnitudes are similar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Magnitude;

/// 2^-25: the exact cutoff below which `-r + 1.0` rounds to `1.0` in `f32`.
const MIN_RATIO: f32 = 0.25 * f32::EPSILON;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn count_inverted_neon(lo: &[f32], hi: &[f32]) -> u32 {
    use std::arch::aarch64::{
        vabsq_f32, vaddvq_u32, vandq_u32, vcgtq_f32, vcltq_f32, vcltzq_s32, vdupq_n_f32,
        vdupq_n_u32, veorq_s32, vld1q_f32, vmaxnmq_f32, vmulq_f32, vreinterpretq_s32_f32,
        vsubq_u32,
    };

    let len = lo.len();
    let whole = len & !3;
    let eps = vdupq_n_f32(f32::EPSILON);
    let min_ratio = vdupq_n_f32(MIN_RATIO);
    let two = vdupq_n_f32(2.0);
    let mut acc = vdupq_n_u32(0);
    let mut i = 0;
    // SAFETY: `i + 4 <= len` bounds both slices, and `lo.len() == hi.len()`.
    unsafe {
        while i < whole {
            let l = vld1q_f32(lo.as_ptr().add(i));
            let h = vld1q_f32(hi.as_ptr().add(i));
            let opposite = vcltzq_s32(veorq_s32(
                vreinterpretq_s32_f32(l),
                vreinterpretq_s32_f32(h),
            ));
            let l_abs = vabsq_f32(l);
            let h_abs = vmaxnmq_f32(vabsq_f32(h), eps);
            let gt = vcgtq_f32(l_abs, vmulq_f32(h_abs, min_ratio));
            let lt = vcltq_f32(l_abs, vmulq_f32(h_abs, two));
            let hit = vandq_u32(opposite, vandq_u32(gt, lt));
            acc = vsubq_u32(acc, hit);
            i += 4;
        }
    }
    let mut total = vaddvq_u32(acc);
    for (&l, &h) in lo[i..].iter().zip(&hi[i..]) {
        total += u32::from(Magnitude::inverted(l, h));
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_inverted_avx2(lo: &[f32], hi: &[f32]) -> u32 {
    let mut acc = [0u32; 8];
    let (l_chunks, l_tail) = lo.as_chunks::<8>();
    let (h_chunks, h_tail) = hi.as_chunks::<8>();
    for (lc, hc) in l_chunks.iter().zip(h_chunks) {
        for i in 0..8 {
            acc[i] += u32::from(Magnitude::inverted(lc[i], hc[i]));
        }
    }
    let mut total: u32 = acc.iter().sum();
    for (&l, &h) in l_tail.iter().zip(h_tail) {
        total += u32::from(Magnitude::inverted(l, h));
    }
    total
}

#[inline]
fn count_inverted(lo: &[f32], hi: &[f32]) -> u32 {
    debug_assert_eq!(lo.len(), hi.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled on this target and lengths match.
        unsafe { count_inverted_neon(lo, hi) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if lo.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected and lengths match.
            return unsafe { count_inverted_avx2(lo, hi) };
        }
        count_inverted_scalar(lo, hi)
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        target_arch = "x86_64"
    )))]
    {
        count_inverted_scalar(lo, hi)
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn count_inverted_scalar(lo: &[f32], hi: &[f32]) -> u32 {
    let mut acc = [0u32; 8];
    let (l_chunks, l_tail) = lo.as_chunks::<8>();
    let (h_chunks, h_tail) = hi.as_chunks::<8>();
    for (lc, hc) in l_chunks.iter().zip(h_chunks) {
        for i in 0..8 {
            acc[i] += u32::from(Magnitude::inverted(lc[i], hc[i]));
        }
    }
    let mut total: u32 = acc.iter().sum();
    for (&l, &h) in l_tail.iter().zip(h_tail) {
        total += u32::from(Magnitude::inverted(l, h));
    }
    total
}

impl Magnitude {
    /// 2-D DCT-II of the image: `width` rows of `height` coefficients.
    fn spectrum(
        pixels: &[f32],
        width: usize,
        height: usize,
        threads: usize,
    ) -> Result<Vec<f32>, Error> {
        let exec_w = make_executor(width)?;
        let exec_h = make_executor(height)?;
        let mut a = vec![0.0f32; pixels.len()];
        dct_rows_centered(pixels, &mut a, width, &exec_w, threads)?;
        let mut b = vec![0.0f32; a.len()];
        transpose_bands(&a, &mut b, width, height, threads)?;
        dct_rows(&mut b, height, &exec_h, threads)?;
        Ok(b)
    }

    /// whether the pair has inverted signs and similar magnitudes, i.e.
    /// `-2 < lo / hi < -MIN_RATIO` without paying for a float division.
    #[inline]
    fn inverted(lo: f32, hi: f32) -> bool {
        let opposite = ((lo.to_bits() ^ hi.to_bits()) & 0x8000_0000) != 0;
        let l_abs = lo.abs();
        let h_abs = hi.abs().max(f32::EPSILON);
        opposite && l_abs > h_abs * MIN_RATIO && l_abs < h_abs * 2.0
    }

    /// counts matches for candidates `range..rows - range` over a spectrum of
    /// `rows` rows of `cols` coefficients.
    fn analyse(
        spectrum: &[f32],
        rows: usize,
        cols: usize,
        range: usize,
        threads: usize,
    ) -> Vec<u32> {
        let n = rows.saturating_sub(range.saturating_mul(2));
        let mut counts = vec![0u32; n];
        if n == 0 {
            return counts;
        }
        fn row(spectrum: &[f32], r: usize, cols: usize) -> &[f32] {
            &spectrum[r * cols..(r + 1) * cols]
        }
        let fill = |first: usize, piece: &mut [u32]| {
            for (i, slot) in piece.iter_mut().enumerate() {
                let c = range + first + i;
                let mut total = 0u32;
                for j in 1..=range {
                    let lo = row(spectrum, c - j, cols);
                    let hi = row(spectrum, c + j, cols);
                    total += count_inverted(lo, hi);
                }
                *slot = total;
            }
        };
        // like the sign analysis, only worth threads for much bigger planes
        let threads = if n * range * cols < 1 << 20 {
            1
        } else {
            threads
        };
        let per = per_thread(n, threads);
        let fill = &fill;
        let jobs = counts
            .chunks_mut(per)
            .enumerate()
            .map(|(i, piece)| -> Job<'_> {
                Box::new(move || {
                    fill(i * per, piece);
                    Ok(())
                })
            })
            .collect();
        run_jobs(jobs, threads).expect("analysis cannot fail");
        counts
    }
}

impl Algorithm for Magnitude {
    const NAME: &str = "magnitude";

    fn default_threshold(self) -> f32 {
        0.40
    }

    fn run(
        pixels: &[f32],
        width: usize,
        height: usize,
        range: usize,
        threads: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), Error> {
        let spectrum = Magnitude::spectrum(pixels, width, height, threads)?;
        let widths = Magnitude::analyse(&spectrum, width, height, range, threads);
        // the same coefficients seen the other way round
        let mut transposed = vec![0.0f32; spectrum.len()];
        transpose_bands(&spectrum, &mut transposed, height, width, threads)?;
        let heights = Magnitude::analyse(&transposed, height, width, range, threads);
        Ok((widths, heights))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn div_inverted(lo: f32, hi: f32) -> bool {
        let hi = hi.abs().max(f32::EPSILON).copysign(hi);
        (lo / hi + 1.0).abs() < 1.0
    }

    #[test]
    fn inverted_matches_division_on_edge_cases() {
        let values = [
            0.0f32,
            -0.0,
            f32::EPSILON,
            -f32::EPSILON,
            MIN_RATIO,
            -MIN_RATIO,
            MIN_RATIO * 1.5,
            -MIN_RATIO * 1.5,
            1.0,
            -1.0,
            1.999_999,
            -1.999_999,
            2.0,
            -2.0,
            2.5,
            -2.5,
            3.7,
            -0.42,
        ];
        for &lo in &values {
            for &hi in &values {
                assert_eq!(
                    Magnitude::inverted(lo, hi),
                    div_inverted(lo, hi),
                    "lo={lo:e} hi={hi:e}"
                );
            }
        }
    }

    #[test]
    fn count_inverted_matches_scalar_across_lengths() {
        let special = [
            0.0f32,
            -0.0,
            f32::EPSILON,
            -f32::EPSILON,
            MIN_RATIO,
            -MIN_RATIO,
            2.0,
            -2.0,
            f32::NAN,
            -1.0,
            0.5,
        ];
        let mut seed = 0x1234_5678_u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u32 << 23) as f32) - 1.0
        };
        for len in 0..=35 {
            let lo: Vec<f32> = (0..len)
                .map(|i| {
                    if i < special.len() {
                        special[i]
                    } else {
                        next()
                    }
                })
                .collect();
            let hi: Vec<f32> = (0..len)
                .map(|i| {
                    if i < special.len() {
                        special[(i + 3) % special.len()]
                    } else {
                        next()
                    }
                })
                .collect();
            let want: u32 = lo
                .iter()
                .zip(&hi)
                .map(|(&l, &h)| u32::from(Magnitude::inverted(l, h)))
                .sum();
            assert_eq!(count_inverted(&lo, &hi), want, "len={len}");
        }
    }
}
