//! Posterization: a 256-entry lookup table mapping `GRAY8` to a fixed number
//! of gray levels.
//!
//! The default places the levels evenly:
//!
//! ```text
//! colors = 2 ** bits
//! level  = round(x * (colors - 1) / 255)
//! out    = round(level * 255 / (colors - 1))
//! ```
//!
//! Both steps round ties to even, matching Python's `round()` and Pillow's
//! `Image.point()` with a float-returning lambda.
//!
//! The reference then calls `quantize(colors, dither=NONE)` and converts back to
//! `L`. That step is redundant and is deliberately omitted: for every `bits` in
//! `1..=8` the mapping above already produces exactly `colors` distinct gray
//! values, and Pillow's quantized output is byte-identical to its input. See
//! `IMPLEMENTATIONS.md` §4.4 and `docs/FINDINGS.md` §6.1.
//!
//! [`lloyd_max_levels`] places the levels where a frame's histogram has mass
//! instead, by running the Lloyd-Max solver. The levels come back unrounded,
//! and [`posterize_lut_from_levels_u8`] turns them into the table the plane
//! walk applies. See `docs/FINDINGS.md` §6.3.
//!
//! [`measure_lut_banding`] and [`select_auto_posterize`] check a candidate LUT
//! for localized false contours and smooth-region tone drift so gradients are
//! left alone while antialiased lineart and flat fills still posterize cleanly.

/// The smallest number of bits the filter accepts.
pub const MIN_BITS: u8 = 1;
/// The largest number of bits the filter accepts.
pub const MAX_BITS: u8 = 8;

/// Maximum bit depth held by a VapourSynth integer sample.
pub const MAX_INTEGER_SAMPLE_BITS: u8 = 16;

/// Lloyd-Max refinement passes
pub const LLOYD_ITERATIONS: u32 = 40;

/// Maximum per-block false-contour pair percentage allowed for automatic 4-bit posterization.
pub const AUTO_MAX_BLOCK_FC_PCT: f64 = 1.5;

/// Maximum per-block smooth-interior mean absolute error (in 0..=255 levels) allowed for
/// automatic 4-bit posterization.
pub const AUTO_MAX_BLOCK_SMOOTH_MAE: f64 = 1.5;

/// Default quantized jump (in 0..=255 levels) counted as a false contour on a gentle step.
pub const DEFAULT_FALSE_CONTOUR_JUMP: u8 = 8;

/// Builds the 256-entry `GRAY8` lookup table for one posterization depth.
///
/// Returns [`None`] when `bits` is outside `1..=8`.
#[must_use]
pub const fn posterize_lut(bits: u8) -> Option<[u8; 256]> {
    if bits < MIN_BITS || bits > MAX_BITS {
        return None;
    }

    let levels = (1u32 << bits) - 1;
    let mut table = [0u8; 256];
    let mut value = 0u32;

    while value < 256 {
        let level = round_ratio_ties_even(value * levels, 255);
        table[value as usize] = round_ratio_ties_even(level * 255, levels) as u8;
        value += 1;
    }

    Some(table)
}

/// Reason a wider posterization table could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PosterizeError {
    /// `bits` is outside `1..=sample_depth` or `sample_depth` is outside `1..=16`.
    InvalidBits,
    /// The table could not reserve its bounded storage.
    Allocation,
}

impl PosterizeError {
    /// A message suitable for the filter boundary.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::InvalidBits => "posterization bits must be between 1 and the sample depth",
            Self::Allocation => "could not allocate the posterization lookup table",
        }
    }
}

/// Builds a lookup table for an integer sample depth above 8 bits.
///
/// Both the input and output range span the complete legal range for
/// `sample_depth`, even when that range is narrower than `u16`.
pub fn posterize_lut_u16(bits: u8, sample_depth: u8) -> Result<Vec<u16>, PosterizeError> {
    if !(1..=MAX_INTEGER_SAMPLE_BITS).contains(&sample_depth) || bits == 0 || bits > sample_depth {
        return Err(PosterizeError::InvalidBits);
    }

    let max_value = (1u32 << sample_depth) - 1;
    let levels = (1u32 << bits) - 1;
    let length = max_value as usize + 1;
    let mut table = Vec::new();
    table
        .try_reserve_exact(length)
        .map_err(|_| PosterizeError::Allocation)?;
    table.resize(length, 0);

    for (value, target) in table.iter_mut().enumerate() {
        let level = round_ratio_ties_even(value as u32 * levels, max_value);
        *target = round_ratio_ties_even(level * max_value, levels) as u16;
    }

    Ok(table)
}

/// Chooses `colors` gray levels for `counts` with Lloyd-Max, the one-dimensional
/// k-means solver.
///
/// `counts[i]` is how many samples hold code value `i`, so the histogram's own
/// length fixes the code-value range. The first and last level stay pinned to
/// zero and the highest code value, which is what the reference does, and a
/// bucket that holds no sample keeps the even level it started on. Levels come
/// back ascending and distinct, and unrounded: the reference keeps them as
/// floats and rounds only when it writes the table.
///
/// Returns [`PosterizeError::InvalidBits`] for fewer than two colors, for more
/// colors than code values, or for an empty histogram, and
/// [`PosterizeError::Allocation`] when the bounded working storage cannot be
/// reserved.
pub fn lloyd_max_levels(counts: &[u64], colors: usize) -> Result<Vec<f64>, PosterizeError> {
    let code_values = counts.len();
    let max_value = code_values
        .checked_sub(1)
        .ok_or(PosterizeError::InvalidBits)?;
    if colors < 2 || colors > code_values {
        return Err(PosterizeError::InvalidBits);
    }

    let last = colors - 1;
    let mut levels: Vec<f64> = Vec::new();
    let mut counts_before: Vec<u64> = Vec::new();
    let mut totals_before: Vec<u64> = Vec::new();
    let mut starts: Vec<usize> = Vec::new();
    levels
        .try_reserve_exact(colors)
        .map_err(|_| PosterizeError::Allocation)?;
    counts_before
        .try_reserve_exact(code_values + 1)
        .map_err(|_| PosterizeError::Allocation)?;
    totals_before
        .try_reserve_exact(code_values + 1)
        .map_err(|_| PosterizeError::Allocation)?;
    starts
        .try_reserve_exact(colors + 1)
        .map_err(|_| PosterizeError::Allocation)?;

    for index in 0..colors {
        levels.push(max_value as f64 * index as f64 / last as f64);
    }

    // A bucket is one range of code values, so its weight and its total come out
    // of two prefix sums instead of a walk over the histogram. One refinement
    // pass then costs `colors` steps rather than one step per code value.
    let mut running_counts = 0u64;
    let mut running_totals = 0u64;
    counts_before.push(0);
    totals_before.push(0);
    for (value, &weight) in counts.iter().enumerate() {
        running_counts = running_counts.saturating_add(weight);
        running_totals = running_totals.saturating_add(weight.saturating_mul(value as u64));
        counts_before.push(running_counts);
        totals_before.push(running_totals);
    }

    for _ in 0..LLOYD_ITERATIONS {
        fill_bucket_starts(&levels, max_value, &mut starts);

        // Every interior level moves to the mean of its bucket. Both ends are
        // pinned, which is the reference's `range(1, colors - 1)`.
        //
        // A pass that leaves every level at the same bits cannot move the next
        // one: identical levels give identical bucket starts, those starts
        // query the same untouched prefix sums, and the same means come back.
        // The loop exits there, so the remaining passes would rewrite the same
        // numbers. `to_bits` is the exact test; an epsilon or a comparison of
        // the rounded table would stop on a pass that still moves a level.
        let mut changed = false;
        for index in 1..last {
            let low = starts[index];
            let high = starts[index + 1];
            let weight = counts_before[high].saturating_sub(counts_before[low]);
            if weight == 0 {
                continue;
            }
            let total = totals_before[high].saturating_sub(totals_before[low]);
            let mean = total as f64 / weight as f64;
            let level = levels[index];
            if mean.to_bits() != level.to_bits() {
                changed = true;
                levels[index] = mean;
            }
        }
        if !changed {
            break;
        }
    }

    Ok(levels)
}

/// Builds a 256-entry 8-bit table that maps every code value to its nearest
/// level.
///
/// `levels` must be ascending and hold 8-bit code values. A value exactly on
/// the midpoint between two levels takes the higher level, matching
/// `numpy.digitize`'s half-open bins, and a level itself rounds ties to even the
/// way `numpy.round` does.
pub fn posterize_lut_from_levels_u8(levels: &[f64]) -> Result<[u8; 256], PosterizeError> {
    if levels.is_empty() {
        return Err(PosterizeError::InvalidBits);
    }

    let mut starts = Vec::new();
    starts
        .try_reserve_exact(levels.len() + 1)
        .map_err(|_| PosterizeError::Allocation)?;
    fill_bucket_starts(levels, 255, &mut starts);

    let mut table = [0u8; 256];
    let mut cursor = 0usize;
    for (bucket, &level) in levels.iter().enumerate() {
        let value = level.round_ties_even().clamp(0.0, 255.0) as u8;
        let end = starts
            .get(bucket + 1)
            .copied()
            .unwrap_or(256)
            .min(256)
            .max(cursor);
        while cursor < end {
            if let Some(slot) = table.get_mut(cursor) {
                *slot = value;
            }
            cursor += 1;
        }
    }
    Ok(table)
}

/// Builds a table over every code value through `max_value` from `levels`.
///
/// The range spans the format's complete legal range, as [`posterize_lut_u16`]
/// does, and `levels` must be ascending and hold values no greater than
/// `max_value`.
pub fn posterize_lut_from_levels_u16(
    levels: &[f64],
    max_value: u16,
) -> Result<Vec<u16>, PosterizeError> {
    if levels.is_empty() {
        return Err(PosterizeError::InvalidBits);
    }

    let maximum = f64::from(max_value);
    let max = usize::from(max_value);
    let length = max + 1;
    let mut starts = Vec::new();
    let mut table = Vec::new();
    starts
        .try_reserve_exact(levels.len() + 1)
        .map_err(|_| PosterizeError::Allocation)?;
    table
        .try_reserve_exact(length)
        .map_err(|_| PosterizeError::Allocation)?;
    fill_bucket_starts(levels, max, &mut starts);

    // Each bucket owns one range, so the table is written a run at a time. A
    // bucket that owns no code value writes nothing.
    let mut filled = 0usize;
    for (bucket, &level) in levels.iter().enumerate() {
        let start = starts.get(bucket + 1).copied().unwrap_or(length);
        let end = start.min(length).max(filled);
        if end > filled {
            let value = level.round_ties_even().clamp(0.0, maximum) as u16;
            table.resize(end, value);
            filled = end;
        }
    }
    if filled < length {
        let value = levels.last().map_or(0u16, |level| {
            level.round_ties_even().clamp(0.0, maximum) as u16
        });
        table.resize(length, value);
    }
    Ok(table)
}

/// Reason a banding check could not run on a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BandingError {
    /// Dimensions are empty, overflow, `width > stride`, or the buffer is too short.
    InvalidPlane,
    /// The block accumulator storage could not be reserved.
    Allocation,
}

impl BandingError {
    /// A message suitable for the filter boundary.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::InvalidPlane => "invalid plane dimensions or stride for banding analysis",
            Self::Allocation => "could not allocate the banding block accumulators",
        }
    }
}

/// Spatial banding and smooth-region tone-shift diagnostics for a candidate grayscale LUT.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandingReport {
    /// Block edge size in pixels (`clamp(max(w, h) / 40, 64, 128)`).
    pub block_size: usize,
    /// Worst block false-contour percentage: neighbor pairs with `1 <= |g - nb| <= 4`
    /// whose quantized jump meets the false-contour jump threshold.
    pub max_block_fc_pct: f64,
    /// Worst block smooth-interior coverage percentage (`4 < g < 251`, `|dh| <= 3 && |dv| <= 3`).
    pub max_block_smooth_pct: f64,
    /// Worst block smooth-interior MAE over blocks with `>= 5%` smooth-interior coverage.
    pub max_block_smooth_mae: f64,
    /// Whole-image mean absolute quantization error.
    pub overall_mae: f64,
}

impl BandingReport {
    /// Whether both localized metrics stay within the given limits.
    #[must_use]
    pub fn passes(&self, max_fc_pct: f64, max_smooth_mae: f64) -> bool {
        self.max_block_fc_pct <= max_fc_pct && self.max_block_smooth_mae <= max_smooth_mae
    }

    /// Whether the report stays within the default automatic posterization limits.
    #[must_use]
    pub fn passes_auto(&self) -> bool {
        self.passes(AUTO_MAX_BLOCK_FC_PCT, AUTO_MAX_BLOCK_SMOOTH_MAE)
    }
}

/// Selected automatic posterization candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PosterizeChoice {
    /// Target PNG bit depth (`1`, `2`, or `4`).
    pub bits: u8,
    /// True when the plane already has `<= 1 << bits` distinct gray values (zero loss).
    pub lossless: bool,
    /// 256-entry grayscale LUT to apply.
    pub lut: [u8; 256],
    /// Banding measurements for the chosen LUT (all zeros when `lossless`).
    pub report: BandingReport,
}

/// Outcome of [`select_auto_posterize`].
#[expect(
    clippy::large_enum_variant,
    reason = "returned once per plane, never stored in collections"
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AutoPosterizeDecision {
    /// Safe to posterize with the chosen LUT.
    Apply(PosterizeChoice),
    /// Skipped because posterizing would cause visible banding.
    SkipBanding(BandingReport),
}

#[derive(Default, Clone, Copy)]
struct BlockAcc {
    pixels: u32,
    fc_pairs: u32,
    smooth_pixels: u32,
    smooth_err_sum: u64,
}

/// Block edge size (in pixels) used to localize banding across a plane.
#[must_use]
pub fn auto_block_size(width: usize, height: usize) -> usize {
    (width.max(height) / 40).clamp(64, 128)
}

/// True when every output level used by `counts` after `lut` is an exact uniform `bits`-bit
/// grayscale value (`0..=255` multiples of `255 / ((1 << bits) - 1)`), so native Grayscale PNG
/// encoding (`v >> (8 - bits)`) is lossless instead of needing an indexed `PLTE` chunk.
#[must_use]
pub fn is_exact_uniform_gray_lut(counts: &[u64; 256], lut: &[u8; 256], bits: u8) -> bool {
    let step: u8 = match bits {
        1 => 255,
        2 => 85,
        4 => 17,
        _ => return false,
    };
    counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .all(|(x, _)| lut[x].is_multiple_of(step))
}

fn validate_plane(
    plane_len: usize,
    stride: usize,
    width: usize,
    height: usize,
) -> Result<usize, BandingError> {
    if width == 0 || height == 0 || width > stride {
        return Err(BandingError::InvalidPlane);
    }
    let total = width
        .checked_mul(height)
        .ok_or(BandingError::InvalidPlane)?;
    let end = (height - 1)
        .checked_mul(stride)
        .and_then(|offset| offset.checked_add(width))
        .ok_or(BandingError::InvalidPlane)?;
    if end > plane_len {
        return Err(BandingError::InvalidPlane);
    }
    Ok(total)
}

/// Measure spatial false-contouring and smooth-interior error for `lut` on an 8-bit grayscale
/// plane in a single pass with O(blocks) scratch memory (~16-64 KiB), using
/// [`DEFAULT_FALSE_CONTOUR_JUMP`].
pub fn measure_lut_banding(
    plane: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    lut: &[u8; 256],
) -> Result<BandingReport, BandingError> {
    measure_lut_banding_with_jump(
        plane,
        stride,
        width,
        height,
        lut,
        DEFAULT_FALSE_CONTOUR_JUMP,
    )
}

/// Like [`measure_lut_banding`], with an explicit quantized jump threshold (`fc_jump`) for
/// false-contour neighbor pairs.
pub fn measure_lut_banding_with_jump(
    plane: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    lut: &[u8; 256],
    fc_jump: u8,
) -> Result<BandingReport, BandingError> {
    let total = validate_plane(plane.len(), stride, width, height)?;
    let bs = auto_block_size(width, height);
    let bx_count = width.div_ceil(bs);
    let by_count = height.div_ceil(bs);
    let block_count = bx_count
        .checked_mul(by_count)
        .ok_or(BandingError::InvalidPlane)?;

    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(block_count)
        .map_err(|_| BandingError::Allocation)?;
    blocks.resize(block_count, BlockAcc::default());

    let mut err_lut = [0u8; 256];
    for (g, slot) in err_lut.iter_mut().enumerate() {
        *slot = (g as u8).abs_diff(lut[g]);
    }

    let mut total_err_sum = 0u64;

    // Interior rows (y < height - 1): both right and down neighbors exist.
    for y in 0..height.saturating_sub(1) {
        let row = &plane[y * stride..y * stride + width];
        let next_row = &plane[(y + 1) * stride..(y + 1) * stride + width];
        let row_blk_base = (y / bs) * bx_count;

        for bx in 0..bx_count {
            let x_start = bx * bs;
            let x_end = (x_start + bs).min(width);
            let x_int_end = x_end.min(width - 1);

            let mut fc_pairs = 0u32;
            let mut smooth_pixels = 0u32;
            let mut smooth_err_sum = 0u64;
            let mut blk_err_sum = 0u64;

            if x_start < x_int_end {
                let cur = &row[x_start..x_int_end];
                let right = &row[x_start + 1..x_int_end + 1];
                let down = &next_row[x_start..x_int_end];
                for i in 0..cur.len() {
                    let g = cur[i];
                    let r = right[i];
                    let d = down[i];
                    let err = u64::from(err_lut[usize::from(g)]);
                    blk_err_sum += err;

                    let qg = lut[usize::from(g)];
                    let dh = g.abs_diff(r);
                    let dv = g.abs_diff(d);
                    if dh.wrapping_sub(1) < 4 && qg.abs_diff(lut[usize::from(r)]) >= fc_jump {
                        fc_pairs += 1;
                    }
                    if dv.wrapping_sub(1) < 4 && qg.abs_diff(lut[usize::from(d)]) >= fc_jump {
                        fc_pairs += 1;
                    }
                    let is_smooth = (g > 4) & (g < 251) & (dh <= 3) & (dv <= 3);
                    smooth_pixels += u32::from(is_smooth);
                    smooth_err_sum += if is_smooth { err } else { 0 };
                }
            }
            // Rightmost column (x == width - 1): vertical neighbor only.
            if x_end == width {
                let g = row[width - 1];
                let d = next_row[width - 1];
                blk_err_sum += u64::from(err_lut[usize::from(g)]);
                let dv = g.abs_diff(d);
                if dv.wrapping_sub(1) < 4
                    && lut[usize::from(g)].abs_diff(lut[usize::from(d)]) >= fc_jump
                {
                    fc_pairs += 1;
                }
            }

            let blk = &mut blocks[row_blk_base + bx];
            blk.pixels += (x_end - x_start) as u32;
            blk.fc_pairs += fc_pairs;
            blk.smooth_pixels += smooth_pixels;
            blk.smooth_err_sum += smooth_err_sum;
            total_err_sum += blk_err_sum;
        }
    }

    // Bottom row (y == height - 1): horizontal neighbor only.
    {
        let y = height - 1;
        let row = &plane[y * stride..y * stride + width];
        let row_blk_base = (y / bs) * bx_count;
        for bx in 0..bx_count {
            let x_start = bx * bs;
            let x_end = (x_start + bs).min(width);
            let x_int_end = x_end.min(width - 1);
            let mut fc_pairs = 0u32;
            let mut blk_err_sum = 0u64;
            for x in x_start..x_int_end {
                let g = row[x];
                let r = row[x + 1];
                blk_err_sum += u64::from(err_lut[usize::from(g)]);
                let dh = g.abs_diff(r);
                if dh.wrapping_sub(1) < 4
                    && lut[usize::from(g)].abs_diff(lut[usize::from(r)]) >= fc_jump
                {
                    fc_pairs += 1;
                }
            }
            if x_end == width {
                blk_err_sum += u64::from(err_lut[usize::from(row[width - 1])]);
            }
            let blk = &mut blocks[row_blk_base + bx];
            blk.pixels += (x_end - x_start) as u32;
            blk.fc_pairs += fc_pairs;
            total_err_sum += blk_err_sum;
        }
    }

    let min_block_pixels = ((bs * bs) / 4).max(1) as u32;
    let has_full_block = blocks.iter().any(|b| b.pixels >= min_block_pixels);
    let min_px = if has_full_block { min_block_pixels } else { 1 };

    let mut max_fc = 0.0f64;
    let mut max_sm = 0.0f64;
    let mut max_sm_mae = 0.0f64;

    for blk in &blocks {
        if blk.pixels < min_px {
            continue;
        }
        let px = f64::from(blk.pixels);
        let fc_pct = 100.0 * f64::from(blk.fc_pairs) / (px * 2.0);
        let sm_pct = 100.0 * f64::from(blk.smooth_pixels) / px;
        if fc_pct > max_fc {
            max_fc = fc_pct;
        }
        if sm_pct > max_sm {
            max_sm = sm_pct;
        }
        if sm_pct >= 5.0 && blk.smooth_pixels > 0 {
            let mae = blk.smooth_err_sum as f64 / f64::from(blk.smooth_pixels);
            if mae > max_sm_mae {
                max_sm_mae = mae;
            }
        }
    }

    let overall_mae = total_err_sum as f64 / (total as f64);
    Ok(BandingReport {
        block_size: bs,
        max_block_fc_pct: max_fc,
        max_block_smooth_pct: max_sm,
        max_block_smooth_mae: max_sm_mae,
        overall_mae,
    })
}

/// Choose a safe automatic posterization LUT for an 8-bit grayscale plane.
///
/// - Planes with `<= 2`, `<= 4`, or `<= 16` distinct shades use an exact identity LUT at
///   1/2/4-bit (lossless sub-byte packing).
/// - Otherwise evaluates a 4-bit (16-level) Lloyd-Max LUT with single-pass spatial banding and
///   smooth-interior tone-shift checks, refusing to band smooth gradients or continuous-tone art.
pub fn select_auto_posterize(
    plane: &[u8],
    stride: usize,
    width: usize,
    height: usize,
    counts: &[u64; 256],
) -> Result<AutoPosterizeDecision, BandingError> {
    validate_plane(plane.len(), stride, width, height)?;

    let unique = counts.iter().filter(|&&c| c > 0).count();
    let block_size = auto_block_size(width, height);
    let zero_report = BandingReport {
        block_size,
        max_block_fc_pct: 0.0,
        max_block_smooth_pct: 0.0,
        max_block_smooth_mae: 0.0,
        overall_mae: 0.0,
    };

    if unique <= 16 {
        let bits = if unique <= 2 {
            1
        } else if unique <= 4 {
            2
        } else {
            4
        };
        let identity = core::array::from_fn(|i| i as u8);
        return Ok(AutoPosterizeDecision::Apply(PosterizeChoice {
            bits,
            lossless: true,
            lut: identity,
            report: zero_report,
        }));
    }

    let levels = lloyd_max_levels(counts, 16).map_err(|err| match err {
        PosterizeError::Allocation => BandingError::Allocation,
        PosterizeError::InvalidBits => unreachable!("16 is within 2..=256"),
    })?;
    let lut = posterize_lut_from_levels_u8(&levels).map_err(|err| match err {
        PosterizeError::Allocation => BandingError::Allocation,
        PosterizeError::InvalidBits => unreachable!("16 levels is non-empty"),
    })?;
    let report = measure_lut_banding(plane, stride, width, height, &lut)?;
    if report.passes_auto() {
        Ok(AutoPosterizeDecision::Apply(PosterizeChoice {
            bits: 4,
            lossless: false,
            lut,
            report,
        }))
    } else {
        Ok(AutoPosterizeDecision::SkipBanding(report))
    }
}

/// Fills `starts` with the first code value of every bucket, from `levels`.
///
/// A value belongs to the upper bucket when it is not below the midpoint between
/// two levels, and for an integer value `x` the test `x >= edge` is the same as
/// `x >= ceil(edge)`. Every bucket is therefore one range of code values.
///
/// The result holds `levels.len() + 1` starts, the last one `max_value + 1`. The
/// starts never decrease: `levels` must be ascending, and a midpoint that a caller
/// produces out of order is clamped into place.
fn fill_bucket_starts(levels: &[f64], max_value: usize, starts: &mut Vec<usize>) {
    starts.clear();
    starts.push(0);

    let ceiling = max_value as f64 + 1.0;
    let mut previous = 0usize;
    for index in 0..levels.len().saturating_sub(1) {
        let edge = (levels[index] + levels[index + 1]) / 2.0;
        let bound = if edge.is_finite() {
            edge.ceil().clamp(0.0, ceiling) as usize
        } else {
            max_value + 1
        };
        previous = bound.max(previous);
        starts.push(previous);
    }
    starts.push(max_value + 1);
}

/// Rounds a nonnegative rational number to its nearest integer, with ties to even.
const fn round_ratio_ties_even(numerator: u32, denominator: u32) -> u32 {
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let doubled_remainder = remainder * 2;

    if doubled_remainder > denominator
        || (doubled_remainder == denominator && !quotient.is_multiple_of(2))
    {
        quotient + 1
    } else {
        quotient
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_depth_produces_exactly_two_to_the_bits_levels() {
        for bits in MIN_BITS..=MAX_BITS {
            let table = posterize_lut(bits).expect("in range");
            let mut seen = [false; 256];
            for value in table {
                seen[value as usize] = true;
            }
            let levels = seen.iter().filter(|present| **present).count();
            assert_eq!(levels, 1usize << bits, "bits {bits}");
        }
    }

    #[test]
    fn the_endpoints_are_preserved() {
        for bits in MIN_BITS..=MAX_BITS {
            let table = posterize_lut(bits).expect("in range");
            assert_eq!(table[0], 0, "bits {bits}");
            assert_eq!(table[255], 255, "bits {bits}");
        }
    }

    #[test]
    fn the_levels_are_evenly_spaced() {
        for bits in MIN_BITS..=MAX_BITS {
            let table = posterize_lut(bits).expect("in range");
            let mut levels: Vec<u8> = table.to_vec();
            levels.sort_unstable();
            levels.dedup();
            let colors = 1usize << bits;
            assert_eq!(levels.len(), colors);
            for (index, level) in levels.iter().enumerate() {
                let expected =
                    ((index as f64) * 255.0 / (colors - 1) as f64).round_ties_even() as u8;
                assert_eq!(*level, expected, "bits {bits} level {index}");
            }
        }
    }

    #[test]
    fn eight_bits_is_the_identity() {
        let table = posterize_lut(8).expect("in range");
        assert_eq!(table, core::array::from_fn(|index| index as u8));
    }

    #[test]
    fn the_mapping_is_monotonic() {
        for bits in MIN_BITS..=MAX_BITS {
            let table = posterize_lut(bits).expect("in range");
            assert!(
                table.windows(2).all(|pair| pair[0] <= pair[1]),
                "bits {bits} is not monotonic"
            );
        }
    }

    #[test]
    fn a_depth_outside_the_range_is_rejected() {
        assert!(posterize_lut(0).is_none());
        assert!(posterize_lut(9).is_none());
        assert!(posterize_lut(u8::MAX).is_none());
        assert!(posterize_lut(MIN_BITS).is_some());
        assert!(posterize_lut(MAX_BITS).is_some());
    }

    #[test]
    fn the_midpoint_lands_on_the_nearest_level() {
        // 8 levels: 255/7 = 36.43, so the midpoints are 36, 73, 109, 146, 182, 219.
        let table = posterize_lut(3).expect("in range");
        let mut levels: Vec<u8> = table.to_vec();
        levels.sort_unstable();
        levels.dedup();
        assert_eq!(levels, [0, 36, 73, 109, 146, 182, 219, 255]);
    }

    #[test]
    fn sixteen_bit_posterization_uses_the_full_native_range() {
        for bits in [1, 2, 8, 15, 16] {
            let table = posterize_lut_u16(bits, 16).expect("valid depth");
            assert_eq!(table.len(), 65_536);
            assert_eq!(table[0], 0, "bits {bits}");
            assert_eq!(table[65_535], u16::MAX, "bits {bits}");
            assert!(table.windows(2).all(|pair| pair[0] <= pair[1]));
            let mut seen = vec![false; 65_536];
            for value in table {
                seen[usize::from(value)] = true;
            }
            assert_eq!(
                seen.into_iter().filter(|present| *present).count(),
                1usize << bits,
                "bits {bits}"
            );
        }
    }

    #[test]
    fn lower_integer_depth_uses_its_own_peak_value() {
        let table = posterize_lut_u16(8, 10).expect("valid depth");
        assert_eq!(table.len(), 1_024);
        assert_eq!(table[1_023], 1_023);
        assert_eq!(
            table
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            256
        );
    }

    #[test]
    fn wide_posterization_rejects_bits_above_the_sample_depth() {
        assert_eq!(posterize_lut_u16(0, 16), Err(PosterizeError::InvalidBits));
        assert_eq!(posterize_lut_u16(11, 10), Err(PosterizeError::InvalidBits));
        assert_eq!(posterize_lut_u16(1, 17), Err(PosterizeError::InvalidBits));
    }

    #[test]
    fn lloyd_levels_land_on_the_cluster_means() {
        // One cluster per bucket, so every interior level has mass. The pinned
        // ends stay on the code-value extremes rather than on the clusters.
        // These values come from `lloyd.py` itself; see `docs/FINDINGS.md` §6.3.
        let mut counts = [0u64; 256];
        for shade in [40usize, 90, 200, 250] {
            counts[shade] = 100;
        }

        let levels = lloyd_max_levels(&counts, 4).expect("four colors");
        assert_eq!(levels, [0.0, 90.0, 200.0, 255.0]);
    }

    #[test]
    fn lloyd_keeps_the_even_level_of_an_empty_bucket() {
        // Mass at 40 and 200 only. Bucket 1 spans 43..=127 and stays empty, so
        // it keeps the 85 it started on, and 40 is nearest to the pinned 0.
        let mut counts = [0u64; 256];
        counts[40] = 1_000;
        counts[200] = 1_000;

        let levels = lloyd_max_levels(&counts, 4).expect("four colors");
        assert_eq!(levels, [0.0, 85.0, 200.0, 255.0]);

        let table = posterize_lut_from_levels_u8(&levels).expect("four levels");
        assert_eq!(table[40], 0);
        assert_eq!(table[200], 200);
    }

    #[test]
    fn lloyd_levels_stay_ordered_and_distinct() {
        let mut counts = [0u64; 256];
        for (index, count) in counts.iter_mut().enumerate() {
            *count = ((index * index) % 41) as u64;
        }

        for colors in [2usize, 3, 4, 8, 16, 64, 256] {
            let levels = lloyd_max_levels(&counts, colors).expect("valid colors");
            assert_eq!(levels.len(), colors);
            assert_eq!(levels[0], 0.0, "colors {colors}");
            assert_eq!(levels[colors - 1], 255.0, "colors {colors}");
            assert!(
                levels.windows(2).all(|pair| pair[0] < pair[1]),
                "colors {colors} is not ascending: {levels:?}"
            );
        }
    }

    /// Drops the pass counter, so the fixed-point exit can be compared against
    /// a build that never exits early. Everything else is the shipped solver.
    fn lloyd_with_a_pass_budget(
        counts: &[u64],
        colors: usize,
        budget: u32,
    ) -> Result<Vec<f64>, PosterizeError> {
        let code_values = counts.len();
        let max_value = code_values
            .checked_sub(1)
            .ok_or(PosterizeError::InvalidBits)?;
        if colors < 2 || colors > code_values {
            return Err(PosterizeError::InvalidBits);
        }

        let last = colors - 1;
        let mut levels: Vec<f64> = Vec::new();
        let mut counts_before: Vec<u64> = Vec::new();
        let mut totals_before: Vec<u64> = Vec::new();
        let mut starts: Vec<usize> = Vec::new();
        levels.try_reserve_exact(colors).expect("levels");
        counts_before
            .try_reserve_exact(code_values + 1)
            .expect("counts");
        totals_before
            .try_reserve_exact(code_values + 1)
            .expect("totals");
        starts.try_reserve_exact(colors + 1).expect("starts");

        for index in 0..colors {
            levels.push(max_value as f64 * index as f64 / last as f64);
        }

        let mut running_counts = 0u64;
        let mut running_totals = 0u64;
        counts_before.push(0);
        totals_before.push(0);
        for (value, &weight) in counts.iter().enumerate() {
            running_counts = running_counts.saturating_add(weight);
            running_totals = running_totals.saturating_add(weight.saturating_mul(value as u64));
            counts_before.push(running_counts);
            totals_before.push(running_totals);
        }

        for _ in 0..budget {
            fill_bucket_starts(&levels, max_value, &mut starts);
            for index in 1..last {
                let low = starts[index];
                let high = starts[index + 1];
                let weight = counts_before[high].saturating_sub(counts_before[low]);
                if weight == 0 {
                    continue;
                }
                let total = totals_before[high].saturating_sub(totals_before[low]);
                levels[index] = total as f64 / weight as f64;
            }
        }

        Ok(levels)
    }

    #[test]
    fn lloyd_the_fixed_point_exit_matches_the_full_pass_budget() {
        // The stopping rule is exact rather than approximate, so a solver that
        // breaks on an unchanged pass has to return the same bits as one that
        // keeps going to the pass limit.
        let mut state = 0x2026_1003u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let mut histograms: Vec<[u64; 256]> = Vec::new();
        histograms.push(core::array::from_fn(|_| 1));
        histograms.push(core::array::from_fn(|index| {
            u64::from(index == 40 || index == 200)
        }));
        histograms.push(core::array::from_fn(|index| {
            u64::from(!(40..=210).contains(&index))
        }));
        for _ in 0..8 {
            histograms.push(core::array::from_fn(|_| next() % 4096));
        }
        for _ in 0..8 {
            histograms.push(core::array::from_fn(|index| {
                let cluster = index / 32;
                next() % (1 << (cluster + 1))
            }));
        }

        for counts in &histograms {
            for colors in [2usize, 3, 4, 16, 64, 256] {
                let Ok(exhaustive) = lloyd_with_a_pass_budget(counts, colors, LLOYD_ITERATIONS)
                else {
                    continue;
                };
                let early = lloyd_max_levels(counts, colors).expect("valid colors");
                let bits = |values: &[f64]| {
                    values
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    bits(&early),
                    bits(&exhaustive),
                    "colors {colors} moved with the early exit"
                );
            }
        }
    }

    #[test]
    fn lloyd_is_the_identity_at_the_sample_depth() {
        let counts = [1u64; 256];
        let levels = lloyd_max_levels(&counts, 256).expect("one level per code value");
        let expected: Vec<f64> = (0..=255).map(f64::from).collect();
        assert_eq!(levels, expected);

        let table = posterize_lut_from_levels_u8(&levels).expect("256 levels");
        assert_eq!(table, core::array::from_fn(|index| index as u8));
    }

    #[test]
    fn lloyd_refuses_impossible_color_counts() {
        assert_eq!(lloyd_max_levels(&[], 2), Err(PosterizeError::InvalidBits));

        let counts = [1u64; 4];
        assert_eq!(
            lloyd_max_levels(&counts, 0),
            Err(PosterizeError::InvalidBits)
        );
        assert_eq!(
            lloyd_max_levels(&counts, 1),
            Err(PosterizeError::InvalidBits)
        );
        assert_eq!(
            lloyd_max_levels(&counts, 5),
            Err(PosterizeError::InvalidBits)
        );
        assert!(lloyd_max_levels(&counts, 4).is_ok());
    }

    #[test]
    fn a_table_from_levels_takes_the_nearest_level_with_ties_to_even() {
        // The hand-solved 8-value case: mass at 2 and 6 with four colors settles
        // on levels [0, 2, 14/3, 7], so the emitted 14/3 rounds to 5 and the
        // boundaries sit on the midpoints 3.333 and 5.833.
        let mut counts = [0u64; 8];
        counts[2] = 4;
        counts[6] = 4;

        let levels = lloyd_max_levels(&counts, 4).expect("four colors");
        assert_eq!(levels[0], 0.0);
        assert_eq!(levels[1], 2.0);
        assert!((levels[2] - 14.0 / 3.0).abs() < 1e-12, "got {}", levels[2]);
        assert_eq!(levels[3], 7.0);

        let table = posterize_lut_from_levels_u8(&levels).expect("four levels");
        assert_eq!(table[..8], [0, 2, 2, 2, 5, 5, 7, 7]);

        // A level of its own rounds ties to even, so 2.5 and 4.5 become 2 and 4.
        let even = posterize_lut_from_levels_u8(&[0.0, 2.5, 4.5, 7.0]).expect("four levels");
        assert_eq!(even[..8], [0, 0, 2, 2, 4, 4, 7, 7]);
    }

    #[test]
    fn a_wide_table_from_levels_spans_the_native_range() {
        let levels = [0.0, 512.0, 1_023.0];
        let table = posterize_lut_from_levels_u16(&levels, 1_023).expect("three levels");
        assert_eq!(table.len(), 1_024);
        assert_eq!(table[0], 0);
        assert_eq!(table[255], 0);
        assert_eq!(table[256], 512, "the midpoint goes to the higher level");
        assert_eq!(table[767], 512);
        assert_eq!(
            table[768], 1_023,
            "the second midpoint goes to the higher level"
        );
        assert_eq!(table[1_023], 1_023);
        assert!(table.windows(2).all(|pair| pair[0] <= pair[1]));

        assert_eq!(
            posterize_lut_from_levels_u16(&[], 1_023),
            Err(PosterizeError::InvalidBits)
        );
        assert_eq!(
            posterize_lut_from_levels_u8(&[]),
            Err(PosterizeError::InvalidBits)
        );
    }

    fn hist_of(gray: &[u8]) -> [u64; 256] {
        let mut h = [0u64; 256];
        for &v in gray {
            h[usize::from(v)] += 1;
        }
        h
    }

    /// Synthesize antialiased 1-bit lineart (crisp diagonal strokes + fine crosshatching
    /// blurred 1 px so edge transitions span many intermediate gray values).
    fn make_antialiased_lineart(w: usize, h: usize) -> Vec<u8> {
        let mut raw = vec![255u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let diag1 = (x + y) % 29 < 3;
                let diag2 = x.abs_diff(y) % 41 < 2;
                let border = x % 256 < 4 || y % 256 < 4;
                if diag1 || diag2 || border {
                    raw[y * w + x] = 0;
                }
            }
        }
        let mut aa = vec![255u8; w * h];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let sum = u32::from(raw[(y - 1) * w + (x - 1)])
                    + 2 * u32::from(raw[(y - 1) * w + x])
                    + u32::from(raw[(y - 1) * w + (x + 1)])
                    + 2 * u32::from(raw[y * w + (x - 1)])
                    + 4 * u32::from(raw[y * w + x])
                    + 2 * u32::from(raw[y * w + (x + 1)])
                    + u32::from(raw[(y + 1) * w + (x - 1)])
                    + 2 * u32::from(raw[(y + 1) * w + x])
                    + u32::from(raw[(y + 1) * w + (x + 1)]);
                let base = (sum / 16) as u8;
                aa[y * w + x] = if base > 0 && base < 255 {
                    base.saturating_add(((x + 3 * y) % 7) as u8).min(254)
                } else {
                    base
                };
            }
        }
        aa
    }

    #[test]
    fn antialiased_lineart_passes_auto_4bit() {
        let (w, h) = (512, 512);
        let gray = make_antialiased_lineart(w, h);
        let hist = hist_of(&gray);
        assert!(hist.iter().filter(|&&c| c > 0).count() > 16);
        match select_auto_posterize(&gray, w, w, h, &hist).expect("valid plane") {
            AutoPosterizeDecision::Apply(c) => {
                assert_eq!(c.bits, 4);
                assert!(!c.lossless);
                assert!(c.report.passes_auto());
            }
            AutoPosterizeDecision::SkipBanding(r) => {
                panic!("expected antialiased lineart to pass 4-bit, got skip: {r:?}");
            }
        }
    }

    #[test]
    fn flat_solid_gray_fills_pass_with_near_zero_smooth_mae() {
        let (w, h) = (512, 512);
        let mut gray = make_antialiased_lineart(w, h);
        for (y0, val) in [(20usize, 128u8), (180, 192), (340, 224)] {
            for y in y0..y0 + 140 {
                for x in 20..160 {
                    gray[y * w + x] = val;
                }
            }
        }
        let hist = hist_of(&gray);
        match select_auto_posterize(&gray, w, w, h, &hist).expect("valid plane") {
            AutoPosterizeDecision::Apply(c) => {
                assert_eq!(c.bits, 4);
                assert!(
                    c.report.max_block_smooth_mae < 0.5,
                    "smooth MAE too high: {}",
                    c.report.max_block_smooth_mae
                );
                assert!(c.lut[128].abs_diff(128) <= 1);
                assert!(c.lut[192].abs_diff(192) <= 1);
                assert!(c.lut[224].abs_diff(224) <= 1);
            }
            AutoPosterizeDecision::SkipBanding(r) => {
                panic!("expected flat fills to pass 4-bit, got skip: {r:?}");
            }
        }
    }

    #[test]
    fn single_gradient_panel_rejected_even_on_bw_page() {
        let (w, h) = (1024, 1024);
        let mut gray = make_antialiased_lineart(w, h);
        for y in 200..500 {
            for x in 200..500 {
                gray[y * w + x] = (((x - 200) * 255) / 299) as u8;
            }
        }
        let hist = hist_of(&gray);
        match select_auto_posterize(&gray, w, w, h, &hist).expect("valid plane") {
            AutoPosterizeDecision::SkipBanding(r) => {
                assert!(!r.passes_auto());
            }
            AutoPosterizeDecision::Apply(c) => {
                panic!("expected gradient panel to be rejected, got {c:?}");
            }
        }
    }

    #[test]
    fn subtle_gradient_panel_rejected_by_smooth_mae() {
        let (w, h) = (1024, 1024);
        let mut gray = make_antialiased_lineart(w, h);
        for y in 200..500 {
            for x in 200..500 {
                gray[y * w + x] = (60 + ((x - 200) * 80) / 299) as u8;
            }
        }
        let hist = hist_of(&gray);
        assert!(matches!(
            select_auto_posterize(&gray, w, w, h, &hist).expect("valid plane"),
            AutoPosterizeDecision::SkipBanding(_)
        ));
    }

    #[test]
    fn full_smooth_gradient_rejected() {
        let (w, h) = (512, 512);
        let mut gray = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                gray[y * w + x] = ((x * 255) / (w - 1)) as u8;
            }
        }
        let hist = hist_of(&gray);
        assert!(matches!(
            select_auto_posterize(&gray, w, w, h, &hist).expect("valid plane"),
            AutoPosterizeDecision::SkipBanding(_)
        ));
    }

    #[test]
    fn lossless_fast_paths_for_2_4_16_shades() {
        for (shades, expected_bits) in [
            (vec![32u8, 255], 1u8),
            (vec![0u8, 80, 170, 255], 2u8),
            ((0u8..16).map(|i| i * 16 + 5).collect::<Vec<_>>(), 4u8),
        ] {
            let mut gray = vec![0u8; 256 * 256];
            for (i, slot) in gray.iter_mut().enumerate() {
                *slot = shades[i % shades.len()];
            }
            let hist = hist_of(&gray);
            match select_auto_posterize(&gray, 256, 256, 256, &hist).expect("valid plane") {
                AutoPosterizeDecision::Apply(c) => {
                    assert_eq!(c.bits, expected_bits);
                    assert!(c.lossless);
                    for &s in &shades {
                        assert_eq!(c.lut[usize::from(s)], s);
                    }
                }
                AutoPosterizeDecision::SkipBanding(r) => {
                    panic!("expected lossless {expected_bits}-bit, got {r:?}");
                }
            }
        }
    }

    #[test]
    fn resolution_scaling_and_uniform_lut_check() {
        assert_eq!(auto_block_size(1500, 2150), 64);
        assert_eq!(auto_block_size(3525, 4950), 123);
        assert_eq!(auto_block_size(6000, 9000), 128);

        let mut hist = [0u64; 256];
        hist[0] = 100;
        hist[128] = 100;
        hist[255] = 100;
        let uniform = posterize_lut(4).expect("4-bit");
        assert!(is_exact_uniform_gray_lut(&hist, &uniform, 4));
        let mut non_uniform = uniform;
        non_uniform[128] = 128;
        assert!(!is_exact_uniform_gray_lut(&hist, &non_uniform, 4));
    }

    #[test]
    fn measure_lut_banding_matches_reference_across_edge_dims_and_strides() {
        let lut = core::array::from_fn(|i| ((i / 16) * 17) as u8);
        for &(w, h, pad) in &[
            (1usize, 1usize, 0usize),
            (1, 7, 3),
            (7, 1, 5),
            (63, 65, 0),
            (64, 64, 17),
            (137, 199, 11),
        ] {
            let stride = w + pad;
            // Deliberately keep the last row unpadded (matching Histogram::from_plane).
            let buf_len = (h - 1) * stride + w;
            let mut plane = vec![0xAAu8; buf_len];
            for y in 0..h {
                for x in 0..w {
                    plane[y * stride + x] = ((x * 2 + y * 3) % 256) as u8;
                }
            }
            let got = measure_lut_banding(&plane, stride, w, h, &lut).expect("valid plane");

            let bs = auto_block_size(w, h);
            let bx_n = w.div_ceil(bs);
            let by_n = h.div_ceil(bs);
            let mut blocks = vec![BlockAcc::default(); bx_n * by_n];
            let mut total_err = 0u64;
            for y in 0..h {
                for x in 0..w {
                    let blk = &mut blocks[(y / bs) * bx_n + (x / bs)];
                    blk.pixels += 1;
                    let g = plane[y * stride + x];
                    let q = lut[usize::from(g)];
                    let err = u64::from(g.abs_diff(q));
                    total_err += err;
                    let dh = (x + 1 < w).then(|| {
                        let r = plane[y * stride + x + 1];
                        let d = g.abs_diff(r);
                        if (1..=4).contains(&d)
                            && q.abs_diff(lut[usize::from(r)]) >= DEFAULT_FALSE_CONTOUR_JUMP
                        {
                            blk.fc_pairs += 1;
                        }
                        d
                    });
                    let dv = (y + 1 < h).then(|| {
                        let b = plane[(y + 1) * stride + x];
                        let d = g.abs_diff(b);
                        if (1..=4).contains(&d)
                            && q.abs_diff(lut[usize::from(b)]) >= DEFAULT_FALSE_CONTOUR_JUMP
                        {
                            blk.fc_pairs += 1;
                        }
                        d
                    });
                    if g > 4
                        && g < 251
                        && let (Some(dh), Some(dv)) = (dh, dv)
                        && dh <= 3
                        && dv <= 3
                    {
                        blk.smooth_pixels += 1;
                        blk.smooth_err_sum += err;
                    }
                }
            }
            let min_bp = ((bs * bs) / 4).max(1) as u32;
            let min_px = if blocks.iter().any(|b| b.pixels >= min_bp) {
                min_bp
            } else {
                1
            };
            let (mut mfc, mut msm, mut mmae) = (0.0f64, 0.0f64, 0.0f64);
            for b in &blocks {
                if b.pixels < min_px {
                    continue;
                }
                let px = f64::from(b.pixels);
                let fc = 100.0 * f64::from(b.fc_pairs) / (px * 2.0);
                let sm = 100.0 * f64::from(b.smooth_pixels) / px;
                mfc = mfc.max(fc);
                msm = msm.max(sm);
                if sm >= 5.0 && b.smooth_pixels > 0 {
                    mmae = mmae.max(b.smooth_err_sum as f64 / f64::from(b.smooth_pixels));
                }
            }
            let expected = BandingReport {
                block_size: bs,
                max_block_fc_pct: mfc,
                max_block_smooth_pct: msm,
                max_block_smooth_mae: mmae,
                overall_mae: total_err as f64 / ((w * h) as f64),
            };
            assert_eq!(got, expected, "dims={w}x{h} stride={stride}");
        }
    }

    #[test]
    fn custom_fc_jump_changes_false_contour_sensitivity() {
        let (w, h) = (128, 128);
        let mut gray = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                gray[y * w + x] = ((x * 2) % 256) as u8;
            }
        }
        // 5-bit uniform LUT has ~8-level steps; jump=12 ignores them while jump=6 counts them.
        let lut = posterize_lut(5).expect("5-bit");
        let strict = measure_lut_banding_with_jump(&gray, w, w, h, &lut, 6).expect("valid");
        let loose = measure_lut_banding_with_jump(&gray, w, w, h, &lut, 12).expect("valid");
        assert!(strict.max_block_fc_pct > 0.0);
        assert_eq!(loose.max_block_fc_pct, 0.0);
    }

    #[test]
    fn measure_lut_banding_and_select_reject_invalid_planes() {
        let lut: [u8; 256] = core::array::from_fn(|i| i as u8);
        assert_eq!(
            measure_lut_banding(&[], 8, 0, 8, &lut),
            Err(BandingError::InvalidPlane)
        );
        assert_eq!(
            measure_lut_banding(&[], 8, 8, 0, &lut),
            Err(BandingError::InvalidPlane)
        );
        assert_eq!(
            measure_lut_banding(&[0u8; 64], 4, 8, 8, &lut),
            Err(BandingError::InvalidPlane)
        );
        assert_eq!(
            measure_lut_banding(&[0u8; 4], 8, 8, 8, &lut),
            Err(BandingError::InvalidPlane)
        );
        assert_eq!(
            measure_lut_banding(&[0u8; 4], usize::MAX, usize::MAX, usize::MAX, &lut),
            Err(BandingError::InvalidPlane)
        );

        let mut hist = [0u64; 256];
        hist[0] = 1;
        assert_eq!(
            select_auto_posterize(&[0u8; 4], 16, 16, 16, &hist),
            Err(BandingError::InvalidPlane)
        );
    }
}
