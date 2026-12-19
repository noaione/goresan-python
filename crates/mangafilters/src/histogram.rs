//! A stride-aware histogram for integer gray samples through 16 bits.
//!
//! `GRAY8` keeps its fixed 256-bin array. Wider formats allocate one bin for
//! every native code value, and all plane readers visit active samples only.

use crate::luma;

/// Number of shades in an 8-bit sample.
pub const BINS: usize = 256;

/// How many counter tables the 8-bit reader stripes across.
///
/// Four tables are 8 KiB, which stays inside the first level cache, and they
/// break the one-counter chain that flat artwork walks. Random noise rarely
/// repeats a shade, so the four tables and stripe selection cost more instead:
/// four tables reach 1.7x on flat artwork and
/// 0.65x on noise. [`striping_pays`] decides per plane from the plane's own
/// samples, so noise keeps the direct reader.
///
/// The same striping on a 16-bit plane costs more than it saves, because four
/// 512 KiB tables per 16-bit depth exceed the cache that made the 8-bit case
/// win, so the wide reader is always direct.
const U8_STRIPES: usize = 4;

/// The share of sampled neighbour pairs that have to repeat a shade before
/// striping pays.
///
/// Uniform noise repeats a shade about once in 256 neighbours. The recorded
/// artwork workloads repeat at least 41% of them: 100% on a flat plane, 87% on
/// a canvas of two shades, and 49% to 78% on real manga pages. The threshold
/// separates those measurements; sampled rows need not represent the rest of
/// a mixed-content plane.
const STRIPE_MIN_REPEAT_PERCENT: u64 = 5;

/// How many rows the probe compares, spread across the plane.
const PROBE_ROWS: usize = 4;

/// How many short windows the probe compares across each sampled row.
const PROBE_WINDOWS: usize = 4;

/// The maximum adjacent pairs compared in one window: 256 across the plane.
const PROBE_PAIRS_PER_WINDOW: usize = 16;

/// Small planes use the direct reader without paying for a probe or merge.
/// At this size the probe compares at most one pair per 64 active samples.
const STRIPE_MIN_PIXELS: u64 = 16_384;

// Keep the 8-bit histogram inline to avoid a per-frame heap allocation.
#[expect(
    clippy::large_enum_variant,
    reason = "the inline 8-bit histogram avoids a per-frame heap allocation"
)]
#[derive(Clone, Debug, PartialEq, Eq)]
enum Counts {
    U8([u64; BINS]),
    Wide(Vec<u64>),
}

impl Counts {
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::U8(counts) => counts,
            Self::Wide(counts) => counts,
        }
    }
}

/// Whether striping pays for this plane.
///
/// Repeated shades serialize the single counter. A plane of random noise
/// repeats one about once in 256 neighbours and gains nothing, so this samples
/// short windows across a few evenly spaced rows and counts matching pairs.
///
/// The sample is bounded by 256 pairs regardless of width or height. Small
/// planes skip it entirely, avoiding a second full scan of short noise planes.
///
/// This is a cost heuristic: unsampled content can favor a different reader.
/// Both readers produce the same counts.
fn striping_pays(data: &[u8], stride: usize, width: usize, height: usize) -> bool {
    if width < 2 || pixel_count(width, height) < STRIPE_MIN_PIXELS {
        return false;
    }

    let rows = PROBE_ROWS.min(height);
    let pairs = PROBE_PAIRS_PER_WINDOW.min(width - 1);
    let windows = PROBE_WINDOWS.min((width - 1) / pairs);
    let step = if windows > 1 {
        (width - pairs - 1) / (windows - 1)
    } else {
        0
    };
    let mut equal = 0u64;
    let mut total = 0u64;
    for index in 0..rows {
        let row = index * height / rows;
        let start = row * stride;
        let Some(line) = data.get(start..start + width) else {
            return false;
        };
        for window in 0..windows {
            let column = window * step;
            let Some(samples) = line.get(column..column + pairs + 1) else {
                return false;
            };
            for pair in samples.windows(2) {
                if pair[0] == pair[1] {
                    equal += 1;
                }
                total += 1;
            }
        }
    }

    total > 0 && equal * 100 >= total * STRIPE_MIN_REPEAT_PERCENT
}

/// Counts an 8-bit plane into [`U8_STRIPES`] tables and merges them.
///
/// Successive samples go into successive tables, which breaks the one-counter
/// dependency chain flat artwork creates. The merge is exact: these are
/// nonnegative counts, so a saturated partial total and a saturated merge of
/// partial totals agree with the direct increment.
fn striped_counts(data: &[u8], stride: usize, width: usize, height: usize) -> Option<[u64; BINS]> {
    let mut stripes = [[0u64; BINS]; U8_STRIPES];
    for row in 0..height {
        let start = row * stride;
        let line = data.get(start..start + width)?;
        let (chunks, rest) = line.as_chunks::<U8_STRIPES>();
        for chunk in chunks {
            for (table, &value) in stripes.iter_mut().zip(chunk) {
                let count = &mut table[usize::from(value)];
                *count = count.saturating_add(1);
            }
        }
        for &value in rest {
            let count = &mut stripes[0][usize::from(value)];
            *count = count.saturating_add(1);
        }
    }

    let mut counts = [0u64; BINS];
    for striped in &stripes {
        for (bin, count) in striped.iter().enumerate() {
            if let Some(total) = counts.get_mut(bin) {
                *total = total.saturating_add(*count);
            }
        }
    }
    Some(counts)
}

/// Counts an 8-bit plane into one table.
fn direct_counts(data: &[u8], stride: usize, width: usize, height: usize) -> Option<[u64; BINS]> {
    let mut counts = [0u64; BINS];
    for row in 0..height {
        let start = row * stride;
        let line = data.get(start..start + width)?;
        for &value in line {
            if let Some(count) = counts.get_mut(usize::from(value)) {
                *count = count.saturating_add(1);
            }
        }
    }
    Some(counts)
}

/// Pixel counts for every shade from zero through `max_value`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Histogram {
    counts: Counts,
    total_pixels: u64,
    max_value: u16,
}

impl Histogram {
    /// An empty 8-bit histogram.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counts: Counts::U8([0; BINS]),
            total_pixels: 0,
            max_value: u8::MAX as u16,
        }
    }

    /// Counts `height` rows of `width` 8-bit samples, skipping stride padding.
    ///
    /// Returns [`None`] when the described rows do not fit in `data`.
    ///
    /// Two readers produce the same table and this picks between them from the
    /// plane's own samples: see [`striping_pays`].
    #[must_use]
    pub fn from_plane(data: &[u8], stride: usize, width: usize, height: usize) -> Option<Self> {
        if width > stride {
            return None;
        }
        validate_plane_length(data.len(), stride, width, height)?;
        let counts = if striping_pays(data, stride, width, height) {
            striped_counts(data, stride, width, height)?
        } else {
            direct_counts(data, stride, width, height)?
        };
        Some(Self {
            counts: Counts::U8(counts),
            total_pixels: pixel_count(width, height),
            max_value: u8::MAX as u16,
        })
    }

    /// Counts 16-bit words in rows whose stride is measured in bytes.
    ///
    /// Values above `max_value` are clamped to the format maximum. Returns
    /// [`None`] when a row does not fit or the bounded histogram cannot be
    /// allocated.
    #[must_use]
    pub fn from_u16_plane(
        data: &[u8],
        stride: usize,
        width: usize,
        height: usize,
        max_value: u16,
    ) -> Option<Self> {
        let row_bytes = width.checked_mul(2)?;
        if row_bytes > stride {
            return None;
        }
        validate_plane_length(data.len(), stride, row_bytes, height)?;

        let mut counts = Vec::new();
        let length = usize::from(max_value).checked_add(1)?;
        counts.try_reserve_exact(length).ok()?;
        counts.resize(length, 0u64);

        for row in 0..height {
            let start = row * stride;
            for sample in data[start..start + row_bytes].as_chunks::<2>().0 {
                let value = u16::from_ne_bytes(*sample).min(max_value);
                if let Some(count) = counts.get_mut(usize::from(value)) {
                    *count = count.saturating_add(1);
                }
            }
        }

        Some(Self {
            counts: Counts::Wide(counts),
            total_pixels: pixel_count(width, height),
            max_value,
        })
    }

    /// Counts three 8-bit planes into one table through BT.709 luma.
    ///
    /// Gray and YUV slices are counted by [`Histogram::from_plane`], which reads
    /// one plane. An RGB clip has no luma plane, so its BT.709 luma is
    /// computed here instead, which is what makes an RGB page
    /// and the same page decoded as gray report the same properties. The
    /// expression lives in `src/luma.rs`, which vectorises it.
    ///
    /// The counters are striped when the page's own luma repeats, the way the
    /// 8-bit gray reader decides; see [`rgb_striping_pays`].
    ///
    /// Returns [`None`] when a plane's rows do not fit in its slice.
    #[must_use]
    pub fn from_rgb_planes(
        planes: [&[u8]; 3],
        strides: [usize; 3],
        width: usize,
        height: usize,
    ) -> Option<Self> {
        for plane in 0..planes.len() {
            let stride = strides[plane];
            if width > stride {
                return None;
            }
            validate_plane_length(planes[plane].len(), stride, width, height)?;
        }

        let counts = if rgb_striping_pays(planes, strides, width, height) {
            rgb_counts::<U8_STRIPES>(planes, strides, width, height)?
        } else {
            rgb_counts::<1>(planes, strides, width, height)?
        };
        Some(Self {
            counts: Counts::U8(counts),
            total_pixels: pixel_count(width, height),
            max_value: u8::MAX as u16,
        })
    }

    /// Counts three native 16-bit planes into one table through the same luma.
    ///
    /// Values above `max_value` are clamped to it, the way the single-plane
    /// reader clamps them, so a 10 bit plane lands in its own 1024 bins.
    ///
    /// The reader is always direct: four 512 KiB tables per depth exceed the
    /// cache striping depends on, which is why the gray 16-bit reader does not
    /// stripe either.
    ///
    /// Returns [`None`] when a plane's rows do not fit or the bounded table
    /// cannot be allocated.
    #[must_use]
    pub fn from_rgb_u16_planes(
        planes: [&[u8]; 3],
        strides: [usize; 3],
        width: usize,
        height: usize,
        max_value: u16,
    ) -> Option<Self> {
        let row_bytes = width.checked_mul(2)?;
        for plane in 0..planes.len() {
            let stride = strides[plane];
            if row_bytes > stride {
                return None;
            }
            validate_plane_length(planes[plane].len(), stride, row_bytes, height)?;
        }

        let length = usize::from(max_value).checked_add(1)?;
        let mut counts = Vec::new();
        counts.try_reserve_exact(length).ok()?;
        counts.resize(length, 0u64);

        let mut samples = [0u16; LUMA_CHUNK];
        for row in 0..height {
            let starts = [row * strides[0], row * strides[1], row * strides[2]];
            let red = planes[0].get(starts[0]..starts[0] + row_bytes)?;
            let green = planes[1].get(starts[1]..starts[1] + row_bytes)?;
            let blue = planes[2].get(starts[2]..starts[2] + row_bytes)?;

            let mut column = 0;
            while column < width {
                let count = LUMA_CHUNK.min(width - column);
                let start = column * 2;
                let end = start + count * 2;
                luma::rows_u16(
                    &red[start..end],
                    &green[start..end],
                    &blue[start..end],
                    &mut samples[..count],
                );
                for &value in &samples[..count] {
                    let value = value.min(max_value);
                    if let Some(counter) = counts.get_mut(usize::from(value)) {
                        *counter = counter.saturating_add(1);
                    }
                }
                column += count;
            }
        }

        Some(Self {
            counts: Counts::Wide(counts),
            total_pixels: pixel_count(width, height),
            max_value,
        })
    }

    /// Counts an interleaved 8-bit RGB frame through BT.709 luma.
    ///
    /// `stride` is measured in bytes per row. Uses the same adaptive 4-way
    /// striping heuristic as [`Histogram::from_rgb_planes`].
    #[must_use]
    pub fn from_rgb_interleaved(
        data: &[u8],
        stride: usize,
        width: usize,
        height: usize,
    ) -> Option<Self> {
        let row_bytes = width.checked_mul(3)?;
        if row_bytes > stride {
            return None;
        }
        validate_plane_length(data.len(), stride, row_bytes, height)?;

        let counts = if rgb_interleaved_striping_pays(data, stride, width, height) {
            rgb_interleaved_counts::<U8_STRIPES>(data, stride, width, height)?
        } else {
            rgb_interleaved_counts::<1>(data, stride, width, height)?
        };
        Some(Self {
            counts: Counts::U8(counts),
            total_pixels: pixel_count(width, height),
            max_value: u8::MAX as u16,
        })
    }

    /// Counts an interleaved native 16-bit RGB frame through BT.709 luma.
    ///
    /// `stride` is measured in `u16` elements per row. Values above
    /// `max_value` are clamped to it.
    #[must_use]
    pub fn from_rgb_u16_interleaved(
        data: &[u16],
        stride: usize,
        width: usize,
        height: usize,
        max_value: u16,
    ) -> Option<Self> {
        let row_samples = width.checked_mul(3)?;
        if row_samples > stride {
            return None;
        }
        validate_plane_length(data.len(), stride, row_samples, height)?;

        let length = usize::from(max_value).checked_add(1)?;
        let mut counts = Vec::new();
        counts.try_reserve_exact(length).ok()?;
        counts.resize(length, 0u64);

        let mut samples = [0u16; LUMA_CHUNK];
        for row in 0..height {
            let start = row * stride;
            let line = data.get(start..start + row_samples)?;
            let mut column = 0;
            while column < width {
                let count = LUMA_CHUNK.min(width - column);
                let px_start = column * 3;
                let px_end = px_start + count * 3;
                luma::rows_rgb_u16(&line[px_start..px_end], &mut samples[..count]);
                for &value in &samples[..count] {
                    let value = value.min(max_value);
                    if let Some(counter) = counts.get_mut(usize::from(value)) {
                        *counter = counter.saturating_add(1);
                    }
                }
                column += count;
            }
        }

        Some(Self {
            counts: Counts::Wide(counts),
            total_pixels: pixel_count(width, height),
            max_value,
        })
    }

    /// Builds an 8-bit histogram from counts and an independent pixel total.
    #[must_use]
    pub const fn from_counts(counts: [u64; BINS], total_pixels: u64) -> Self {
        Self {
            counts: Counts::U8(counts),
            total_pixels,
            max_value: u8::MAX as u16,
        }
    }

    /// Builds a wider histogram from counts and an independent pixel total.
    #[must_use]
    pub fn from_counts_for_range(
        counts: Vec<u64>,
        total_pixels: u64,
        max_value: u16,
    ) -> Option<Self> {
        let length = usize::from(max_value).checked_add(1)?;
        if counts.len() != length {
            return None;
        }
        Some(Self {
            counts: Counts::Wide(counts),
            total_pixels,
            max_value,
        })
    }

    /// The count of every shade in ascending code-value order.
    #[must_use]
    pub fn counts(&self) -> &[u64] {
        self.counts.as_slice()
    }

    /// The maximum code value represented by this histogram.
    #[must_use]
    pub const fn max_value(&self) -> u16 {
        self.max_value
    }

    /// The number of pixels the histogram was built from.
    #[must_use]
    pub const fn total_pixels(&self) -> u64 {
        self.total_pixels
    }

    /// The count of one shade, or zero when it is outside the range.
    #[must_use]
    pub fn count(&self, shade: u16) -> u64 {
        self.counts().get(usize::from(shade)).copied().unwrap_or(0)
    }

    /// The region of interest `first..=last`, if it is a valid bin range.
    #[must_use]
    pub fn region(&self, first: u16, last: u16) -> Option<&[u64]> {
        if first > last {
            return None;
        }
        self.counts().get(usize::from(first)..=usize::from(last))
    }
}

/// Luma samples computed per chunk before they are counted.
///
/// A chunk fits in the stack and in the first level cache, so the arithmetic
/// and the counter updates that follow it interleave over one row instead of
/// splitting a plane into two passes over memory.
const LUMA_CHUNK: usize = 1024;

/// Counts the luma of three 8-bit planes into one table, or four when the page
/// repeats its shades.
///
/// Returns [`None`] when a row does not fit in its slice.
fn rgb_counts<const STRIPES: usize>(
    planes: [&[u8]; 3],
    strides: [usize; 3],
    width: usize,
    height: usize,
) -> Option<[u64; BINS]> {
    // The stripe count is a constant here, so the mask folds and the table
    // index is provably in range; a runtime mask costs a bounds check per
    // sample, which is most of the scatter's cost.
    let mut tables = [[0u64; BINS]; STRIPES];
    let mut samples = [0u8; LUMA_CHUNK];

    for row in 0..height {
        let starts = [row * strides[0], row * strides[1], row * strides[2]];
        let red = planes[0].get(starts[0]..starts[0] + width)?;
        let green = planes[1].get(starts[1]..starts[1] + width)?;
        let blue = planes[2].get(starts[2]..starts[2] + width)?;

        let mut column = 0;
        while column < width {
            let count = LUMA_CHUNK.min(width - column);
            let end = column + count;
            luma::rows_u8(
                &red[column..end],
                &green[column..end],
                &blue[column..end],
                &mut samples[..count],
            );
            for (offset, &value) in samples[..count].iter().enumerate() {
                let Some(table) = tables.get_mut(offset % STRIPES) else {
                    continue;
                };
                if let Some(counter) = table.get_mut(usize::from(value)) {
                    *counter = counter.saturating_add(1);
                }
            }
            column = end;
        }
    }

    let mut counts = [0u64; BINS];
    for table in &tables {
        for (bin, &count) in table.iter().enumerate() {
            if let Some(total) = counts.get_mut(bin) {
                *total = total.saturating_add(count);
            }
        }
    }
    Some(counts)
}

/// Whether striping pays for this colour page.
///
/// [`striping_pays`] samples 256 neighbour pairs of one plane; this samples the
/// same grid and compares their luma, because flat artwork repeats its luma
/// exactly the way it repeats its samples.
fn rgb_striping_pays(planes: [&[u8]; 3], strides: [usize; 3], width: usize, height: usize) -> bool {
    if width < 2 || pixel_count(width, height) < STRIPE_MIN_PIXELS {
        return false;
    }

    let rows = PROBE_ROWS.min(height);
    let pairs = PROBE_PAIRS_PER_WINDOW.min(width - 1);
    let windows = PROBE_WINDOWS.min((width - 1) / pairs);
    let step = if windows > 1 {
        (width - pairs - 1) / (windows - 1)
    } else {
        0
    };
    let mut samples = [0u8; PROBE_PAIRS_PER_WINDOW + 1];
    let mut equal = 0u64;
    let mut total = 0u64;
    for index in 0..rows {
        let row = index * height / rows;
        let starts = [row * strides[0], row * strides[1], row * strides[2]];
        let (Some(red), Some(green), Some(blue)) = (
            planes[0].get(starts[0]..starts[0] + width),
            planes[1].get(starts[1]..starts[1] + width),
            planes[2].get(starts[2]..starts[2] + width),
        ) else {
            return false;
        };
        for window in 0..windows {
            let column = window * step;
            let span = column..column + pairs + 1;
            let (Some(red), Some(green), Some(blue)) = (
                red.get(span.clone()),
                green.get(span.clone()),
                blue.get(span),
            ) else {
                return false;
            };
            luma::rows_u8(red, green, blue, &mut samples[..pairs + 1]);
            for pair in samples[..=pairs].windows(2) {
                if pair[0] == pair[1] {
                    equal += 1;
                }
                total += 1;
            }
        }
    }

    total > 0 && equal * 100 >= total * STRIPE_MIN_REPEAT_PERCENT
}

fn rgb_interleaved_counts<const STRIPES: usize>(
    data: &[u8],
    stride: usize,
    width: usize,
    height: usize,
) -> Option<[u64; BINS]> {
    let row_bytes = width.checked_mul(3)?;
    let mut tables = [[0u64; BINS]; STRIPES];
    let mut samples = [0u8; LUMA_CHUNK];

    for row in 0..height {
        let start = row * stride;
        let line = data.get(start..start + row_bytes)?;
        let mut column = 0;
        while column < width {
            let count = LUMA_CHUNK.min(width - column);
            let px_start = column * 3;
            let px_end = px_start + count * 3;
            luma::rows_rgb_u8(&line[px_start..px_end], &mut samples[..count]);
            let (chunks, rest) = samples[..count].as_chunks::<STRIPES>();
            for chunk in chunks {
                for (table, &value) in tables.iter_mut().zip(chunk) {
                    let counter = &mut table[usize::from(value)];
                    *counter = counter.saturating_add(1);
                }
            }
            for &value in rest {
                let counter = &mut tables[0][usize::from(value)];
                *counter = counter.saturating_add(1);
            }
            column += count;
        }
    }

    let mut counts = [0u64; BINS];
    for table in &tables {
        for (bin, &count) in table.iter().enumerate() {
            if let Some(total) = counts.get_mut(bin) {
                *total = total.saturating_add(count);
            }
        }
    }
    Some(counts)
}

fn rgb_interleaved_striping_pays(data: &[u8], stride: usize, width: usize, height: usize) -> bool {
    if width < 2 || pixel_count(width, height) < STRIPE_MIN_PIXELS {
        return false;
    }

    let Some(row_bytes) = width.checked_mul(3) else {
        return false;
    };
    let rows = PROBE_ROWS.min(height);
    let pairs = PROBE_PAIRS_PER_WINDOW.min(width - 1);
    let windows = PROBE_WINDOWS.min((width - 1) / pairs);
    let step = if windows > 1 {
        (width - pairs - 1) / (windows - 1)
    } else {
        0
    };
    let mut samples = [0u8; PROBE_PAIRS_PER_WINDOW + 1];
    let mut equal = 0u64;
    let mut total = 0u64;
    for index in 0..rows {
        let row = index * height / rows;
        let start = row * stride;
        let Some(line) = data.get(start..start + row_bytes) else {
            return false;
        };
        for window in 0..windows {
            let column = window * step;
            let px_start = column * 3;
            let px_end = px_start + (pairs + 1) * 3;
            let Some(chunk) = line.get(px_start..px_end) else {
                return false;
            };
            luma::rows_rgb_u8(chunk, &mut samples[..pairs + 1]);
            for pair in samples[..=pairs].windows(2) {
                if pair[0] == pair[1] {
                    equal += 1;
                }
                total += 1;
            }
        }
    }

    total > 0 && equal * 100 >= total * STRIPE_MIN_REPEAT_PERCENT
}

impl Default for Histogram {
    fn default() -> Self {
        Self::new()
    }
}

fn pixel_count(width: usize, height: usize) -> u64 {
    (width as u64).saturating_mul(height as u64)
}

fn validate_plane_length(
    data_length: usize,
    stride: usize,
    row_bytes: usize,
    height: usize,
) -> Option<()> {
    if row_bytes > stride {
        return None;
    }
    if height > 0 {
        let last_row = height - 1;
        let end = last_row.checked_mul(stride)?.checked_add(row_bytes)?;
        if end > data_length {
            return None;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::luma::{luma, luma_u16};

    /// The plain reader written out again, for differential checks.
    fn reference_counts(data: &[u8], stride: usize, width: usize, height: usize) -> [u64; BINS] {
        let mut counts = [0u64; BINS];
        for row in 0..height {
            let start = row * stride;
            for &value in &data[start..start + width] {
                if let Some(count) = counts.get_mut(usize::from(value)) {
                    *count = count.saturating_add(1);
                }
            }
        }
        counts
    }

    #[test]
    fn striping_agrees_with_the_direct_reader() {
        // Flat runs, alternating bytes, a sparse palette, a full ramp and a
        // seeded noise field, each at a stride that has a padding tail.
        let mut state = 0x2026_1003u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for shape in [(1usize, 1usize), (5, 3), (17, 9), (256, 2)] {
            let (width, height) = shape;
            let stride = width + 3;
            for mode in 0..5 {
                let mut data = vec![0xEEu8; stride * height];
                for row in 0..height {
                    for column in 0..width {
                        let index = row * width + column;
                        let value = match mode {
                            0 => 128,
                            1 => u8::from(index % 2 == 0) * 255,
                            2 => [3u8, 40, 128, 255][index % 4],
                            3 => (index % 256) as u8,
                            _ => next() as u8,
                        };
                        data[row * stride + column] = value;
                    }
                }

                let want = reference_counts(&data, stride, width, height);
                let got = Histogram::from_plane(&data, stride, width, height)
                    .expect("the padded rows fit");
                assert_eq!(got.counts(), want, "{width}x{height} mode {mode}");
                assert_eq!(got.total_pixels(), (width * height) as u64);
                assert_eq!(got.counts().iter().sum::<u64>(), (width * height) as u64);
            }
        }
    }

    #[test]
    fn striping_is_chosen_from_the_plane_itself() {
        // The two readers agree on every plane, so the choice is only about
        // cost: a plane whose neighbours repeat takes the striped reader, and
        // one that never repeats a shade takes the direct reader.
        let mut state = 0x2026_1003u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let width = 256;
        let height = 64;
        let stride = width;

        let flat = vec![128u8; stride * height];
        assert!(
            striping_pays(&flat, stride, width, height),
            "a flat plane repeats"
        );

        let mut two_tone = vec![0u8; stride * height];
        for (index, value) in two_tone.iter_mut().enumerate() {
            *value = if (index / 8) % 2 == 0 { 0 } else { 255 };
        }
        assert!(
            striping_pays(&two_tone, stride, width, height),
            "two shades repeat"
        );

        let noise: Vec<u8> = (0..stride * height).map(|_| next() as u8).collect();
        assert!(
            !striping_pays(&noise, stride, width, height),
            "uniform noise repeats a shade about once in 256 neighbours"
        );

        // A plane with no neighbour pair, and an empty one, both leave the
        // direct reader in place.
        assert!(!striping_pays(&flat, stride, 1, height));
        assert!(!striping_pays(&[], stride, width, 0));
    }

    #[test]
    fn small_planes_skip_the_probe_but_wide_flat_rows_keep_striping() {
        // Even flat short planes avoid the probe and the four-table merge.
        let small = vec![128u8; STRIPE_MIN_PIXELS as usize - 1];
        assert!(!striping_pays(&small, small.len(), small.len(), 1));
        assert!(!striping_pays(&small, 256, 256, 4));

        // A wide row can amortize the bounded probe without extra rows.
        let wide = vec![128u8; STRIPE_MIN_PIXELS as usize];
        assert!(striping_pays(&wide, wide.len(), wide.len(), 1));
    }

    #[test]
    fn the_probe_ignores_repeating_stride_padding() {
        // Active samples never repeat; the flat padding cannot select stripes.
        let (width, height, stride) = (17usize, 1024usize, 32usize);
        let mut data = vec![255u8; stride * height];
        for row in 0..height {
            for column in 0..width {
                data[row * stride + column] = column as u8;
            }
        }
        assert!(!striping_pays(&data, stride, width, height));
    }

    #[test]
    fn the_adaptive_reader_reports_the_same_counts_as_the_plain_one() {
        // Every plane the choice can produce has to agree with the plain
        // reader, whichever branch the probe picked.
        let mut state = 0x5eed_2026u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for (width, height) in [
            (64usize, 32usize),
            (257, 5),
            (1, 8),
            (256, 64),
            (65_536, 1),
            (4096, 4),
            (17, 1024),
        ] {
            let stride = width + 5;
            for run in [0u8, 3, 16] {
                let mut data = vec![0u8; stride * height];
                for row in 0..height {
                    for column in 0..width {
                        let value = match run {
                            0 => 200,
                            3 => (column % 3) as u8 * 100,
                            _ => next() as u8,
                        };
                        data[row * stride + column] = value;
                    }
                }
                let got = Histogram::from_plane(&data, stride, width, height)
                    .expect("the padded rows fit");
                assert_eq!(
                    got.counts(),
                    reference_counts(&data, stride, width, height),
                    "{width}x{height} run {run}"
                );
            }
        }
    }
    #[test]
    fn striping_handles_a_row_shorter_than_the_stripe_count() {
        // Four stripes with a one- or two-sample row never reach the later
        // tables, and the merge still has all four to fold.
        for width in [1usize, 2, 3] {
            let data: Vec<u8> = (0..width as u8).map(|value| 40 + value).collect();
            let histogram = Histogram::from_plane(&data, width, width, 1).expect("one row");
            assert_eq!(histogram.total_pixels(), width as u64);
            for column in 0..width as u8 {
                assert_eq!(histogram.count(u16::from(40 + column)), 1);
            }
        }
    }

    #[test]
    fn counts_ignore_stride_padding() {
        let data = [
            1, 2, 3, 200, 200, 200, 200, 200, //
            4, 5, 6, 201, 201, 201, 201, 201,
        ];
        let histogram = Histogram::from_plane(&data, 8, 3, 2).expect("the rows fit");
        assert_eq!(histogram.total_pixels(), 6, "padding is not a pixel");
        for shade in [1u16, 2, 3, 4, 5, 6] {
            assert_eq!(histogram.count(shade), 1);
        }
        for shade in [200u16, 201] {
            assert_eq!(histogram.count(shade), 0, "padding must not be counted");
        }
        assert_eq!(histogram.counts().iter().sum::<u64>(), 6);
    }

    #[test]
    fn a_tightly_packed_plane_works() {
        let data: Vec<u8> = (0..=255).collect();
        let histogram = Histogram::from_plane(&data, 256, 256, 1).expect("the row fits");
        assert_eq!(histogram.total_pixels(), 256);
        assert!(histogram.counts().iter().all(|&count| count == 1));
    }

    #[test]
    fn wide_words_ignore_byte_stride_padding() {
        let samples = [1u16, 2, 3, 4, 5, 6];
        let mut data = vec![0xff; 16];
        for (index, value) in samples.iter().enumerate() {
            let row = index / 3;
            let column = index % 3;
            let offset = row * 8 + column * 2;
            data[offset..offset + 2].copy_from_slice(&value.to_ne_bytes());
        }
        let histogram =
            Histogram::from_u16_plane(&data, 8, 3, 2, u16::MAX).expect("the padded rows fit");
        assert_eq!(histogram.total_pixels(), 6);
        for shade in 1u16..=6 {
            assert_eq!(histogram.count(shade), 1);
        }
        assert_eq!(histogram.count(u16::MAX), 0, "padding is not a sample");
    }

    #[test]
    fn values_above_the_declared_sample_maximum_are_clamped() {
        let data = [u16::MAX.to_ne_bytes()].concat();
        let histogram = Histogram::from_u16_plane(&data, 2, 1, 1, 1023).expect("one sample");
        assert_eq!(histogram.count(1023), 1);
        assert_eq!(histogram.max_value(), 1023);
    }

    #[test]
    fn zero_sized_planes_are_accepted() {
        let histogram = Histogram::from_plane(&[], 0, 0, 0).expect("nothing is read");
        assert_eq!(histogram.total_pixels(), 0);
        assert_eq!(histogram.counts().iter().sum::<u64>(), 0);
    }

    #[test]
    fn a_row_that_does_not_fit_is_rejected() {
        assert!(Histogram::from_plane(&[0; 7], 8, 8, 1).is_none());
        assert!(Histogram::from_plane(&[0; 15], 8, 8, 2).is_none());
        assert!(Histogram::from_plane(&[0; 16], 8, 8, 2).is_some());
        assert!(Histogram::from_plane(&[0; 64], 4, 8, 1).is_none());
        assert!(Histogram::from_u16_plane(&[0; 7], 8, 4, 1, 1023).is_none());
        assert!(Histogram::from_u16_plane(&[0; 16], 6, 4, 1, 1023).is_none());
    }

    #[test]
    fn absurd_sizes_do_not_panic() {
        assert!(Histogram::from_plane(&[0; 8], usize::MAX, usize::MAX, 2).is_none());
        assert!(Histogram::from_plane(&[0; 8], usize::MAX, 0, 2).is_none());
        assert!(Histogram::from_u16_plane(&[0; 8], usize::MAX, usize::MAX, 2, 65_535).is_none());
    }

    #[test]
    fn region_selects_an_inclusive_range() {
        let mut counts = [0u64; BINS];
        counts[0] = 5;
        counts[60] = 7;
        counts[255] = 9;
        let histogram = Histogram::from_counts(counts, 21);
        assert_eq!(histogram.region(0, 60).map(<[u64]>::len), Some(61));
        assert_eq!(histogram.region(0, 255).map(<[u64]>::len), Some(256));
        assert_eq!(histogram.region(195, 255).map(<[u64]>::len), Some(61));
        assert!(histogram.region(60, 0).is_none());
    }

    #[test]
    fn a_wide_histogram_requires_one_bin_per_code_value() {
        assert!(Histogram::from_counts_for_range(vec![0; 1023], 0, 1023).is_none());
        let histogram = Histogram::from_counts_for_range(vec![0; 1024], 0, 1023)
            .expect("1024 bins cover 10 bits");
        assert_eq!(histogram.counts().len(), 1024);
        assert_eq!(histogram.max_value(), 1023);
    }

    /// Fills three planes whose strides differ, with a padding byte no active
    /// sample produces, and returns them with their strides.
    fn rgb_planes(width: usize, height: usize) -> ([Vec<u8>; 3], [usize; 3]) {
        let strides = [width + 3, width + 7, width];
        let mut state = 0x2026_1017u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut planes = [
            vec![0xA5u8; strides[0] * height],
            vec![0xA5u8; strides[1] * height],
            vec![0xA5u8; strides[2] * height],
        ];
        for row in 0..height {
            for column in 0..width {
                for plane in 0..3 {
                    planes[plane][row * strides[plane] + column] = (next() & 0xFF) as u8;
                }
            }
        }
        (planes, strides)
    }

    #[test]
    fn rgb_planes_are_counted_through_their_luma() {
        let (width, height) = (13usize, 7usize);
        let (planes, strides) = rgb_planes(width, height);
        let histogram = Histogram::from_rgb_planes(
            [&planes[0], &planes[1], &planes[2]],
            strides,
            width,
            height,
        )
        .expect("the padded rows fit");

        let mut want = [0u64; BINS];
        for row in 0..height {
            for column in 0..width {
                let red = planes[0][row * strides[0] + column];
                let green = planes[1][row * strides[1] + column];
                let blue = planes[2][row * strides[2] + column];
                want[usize::from(luma(red, green, blue))] += 1;
            }
        }
        assert_eq!(histogram.counts(), want);
        assert_eq!(histogram.total_pixels(), (width * height) as u64);
        assert_eq!(
            histogram.counts().iter().sum::<u64>(),
            (width * height) as u64
        );
    }

    #[test]
    fn rgb_words_are_counted_through_their_luma() {
        let (width, height) = (13usize, 5usize);
        let strides = [width * 2 + 6, width * 2, width * 2 + 2];
        let mut planes = [
            vec![0u8; strides[0] * height],
            vec![0u8; strides[1] * height],
            vec![0u8; strides[2] * height],
        ];
        let mut state = 0x5eed_1017u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for row in 0..height {
            for column in 0..width {
                for plane in 0..3 {
                    let value = (next() % 1024) as u16;
                    let start = row * strides[plane] + column * 2;
                    planes[plane][start..start + 2].copy_from_slice(&value.to_ne_bytes());
                }
            }
        }

        let histogram = Histogram::from_rgb_u16_planes(
            [&planes[0], &planes[1], &planes[2]],
            strides,
            width,
            height,
            1023,
        )
        .expect("the padded rows fit");

        let mut want = [0u64; BINS * 4];
        for row in 0..height {
            for column in 0..width {
                let mut values = [0u16; 3];
                for plane in 0..3 {
                    let start = row * strides[plane] + column * 2;
                    values[plane] =
                        u16::from_ne_bytes([planes[plane][start], planes[plane][start + 1]]);
                }
                let value = luma_u16(values[0], values[1], values[2]).min(1023);
                want[usize::from(value)] += 1;
            }
        }
        assert_eq!(histogram.counts(), &want[..1024]);
        assert_eq!(histogram.total_pixels(), (width * height) as u64);
        assert_eq!(histogram.max_value(), 1023);
    }

    #[test]
    fn an_rgb_plane_that_does_not_fit_is_rejected() {
        let stride = 8usize;
        assert!(
            Histogram::from_rgb_planes([&[0; 8], &[0; 8], &[0; 7]], [stride; 3], 8, 1).is_none()
        );
        assert!(Histogram::from_rgb_planes([&[0; 8], &[0; 8], &[0; 8]], [4, 8, 8], 8, 1).is_none());
        assert!(
            Histogram::from_rgb_u16_planes([&[0; 16], &[0; 16], &[0; 15]], [16; 3], 8, 1, 1023)
                .is_none()
        );
        assert!(
            Histogram::from_rgb_u16_planes(
                [&[0; 16], &[0; 16], &[0; 16]],
                [15, 16, 16],
                8,
                1,
                1023
            )
            .is_none()
        );
    }

    #[test]
    fn interleaved_rgb_matches_planar_readers() {
        let (width, height) = (257usize, 70usize);
        let planar_strides = [width, width, width];
        let stride8 = width * 3 + 5;
        let stride16 = width * 3 + 4;
        let mut state = 0xfeed_face_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for mode in 0..2 {
            let mut planes8 = [
                vec![0u8; width * height],
                vec![0u8; width * height],
                vec![0u8; width * height],
            ];
            let mut inter8 = vec![0xAAu8; stride8 * height];
            let mut planes16 = [
                vec![0u8; width * height * 2],
                vec![0u8; width * height * 2],
                vec![0u8; width * height * 2],
            ];
            let mut inter16 = vec![0xFFF0u16; stride16 * height];

            for y in 0..height {
                for x in 0..width {
                    let (r8, g8, b8) = if mode == 0 {
                        (120u8, 125u8, 130u8)
                    } else {
                        (next() as u8, next() as u8, next() as u8)
                    };
                    let idx = y * width + x;
                    planes8[0][idx] = r8;
                    planes8[1][idx] = g8;
                    planes8[2][idx] = b8;
                    let base8 = y * stride8 + x * 3;
                    inter8[base8..base8 + 3].copy_from_slice(&[r8, g8, b8]);

                    let (r16, g16, b16) = if mode == 0 {
                        (500u16, 510u16, 520u16)
                    } else {
                        (
                            (next() % 1100) as u16,
                            (next() % 1100) as u16,
                            (next() % 1100) as u16,
                        )
                    };
                    planes16[0][idx * 2..idx * 2 + 2].copy_from_slice(&r16.to_ne_bytes());
                    planes16[1][idx * 2..idx * 2 + 2].copy_from_slice(&g16.to_ne_bytes());
                    planes16[2][idx * 2..idx * 2 + 2].copy_from_slice(&b16.to_ne_bytes());
                    let base16 = y * stride16 + x * 3;
                    inter16[base16..base16 + 3].copy_from_slice(&[r16, g16, b16]);
                }
            }

            let want8 = Histogram::from_rgb_planes(
                [&planes8[0], &planes8[1], &planes8[2]],
                planar_strides,
                width,
                height,
            )
            .unwrap();
            let got8 = Histogram::from_rgb_interleaved(&inter8, stride8, width, height).unwrap();
            assert_eq!(got8.counts(), want8.counts(), "u8 mode {mode}");
            assert_eq!(got8.total_pixels(), want8.total_pixels());

            let want16 = Histogram::from_rgb_u16_planes(
                [&planes16[0], &planes16[1], &planes16[2]],
                [width * 2; 3],
                width,
                height,
                1023,
            )
            .unwrap();
            let got16 =
                Histogram::from_rgb_u16_interleaved(&inter16, stride16, width, height, 1023)
                    .unwrap();
            assert_eq!(got16.counts(), want16.counts(), "u16 mode {mode}");
            assert_eq!(got16.max_value(), 1023);
        }

        // Zero-sized and invalid bounds
        assert_eq!(
            Histogram::from_rgb_interleaved(&[], 0, 0, 0)
                .unwrap()
                .total_pixels(),
            0
        );
        assert!(Histogram::from_rgb_interleaved(&[0; 23], 24, 8, 1).is_none());
        assert!(Histogram::from_rgb_interleaved(&[0; 24], 23, 8, 1).is_none());
        assert_eq!(
            Histogram::from_rgb_u16_interleaved(&[], 0, 0, 0, 1023)
                .unwrap()
                .total_pixels(),
            0
        );
        assert!(Histogram::from_rgb_u16_interleaved(&[0; 23], 24, 8, 1, 1023).is_none());
        assert!(Histogram::from_rgb_u16_interleaved(&[0; 24], 23, 8, 1, 1023).is_none());
    }
}
