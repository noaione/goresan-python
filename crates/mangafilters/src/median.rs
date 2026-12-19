//! A replicated-edge 3x3 median histogram, matching Pillow's rank filter.

use crate::histogram::{BINS, Histogram};
use crate::luma;

macro_rules! median9 {
    ($order:ident, $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $i:ident) => {
        $order(&mut $b, &mut $c);
        $order(&mut $e, &mut $f);
        $order(&mut $h, &mut $i);
        $order(&mut $a, &mut $b);
        $order(&mut $d, &mut $e);
        $order(&mut $g, &mut $h);
        $order(&mut $b, &mut $c);
        $order(&mut $e, &mut $f);
        $order(&mut $h, &mut $i);
        $order(&mut $a, &mut $d);
        $order(&mut $f, &mut $i);
        $order(&mut $e, &mut $h);
        $order(&mut $d, &mut $g);
        $order(&mut $b, &mut $e);
        $order(&mut $c, &mut $f);
        $order(&mut $e, &mut $h);
        $order(&mut $e, &mut $c);
        $order(&mut $g, &mut $e);
        $order(&mut $e, &mut $c);
    };
}

/// The middle of nine `u16` samples, using a fixed selection network.
#[inline]
fn middle(values: [u16; 9]) -> u16 {
    let [
        mut a,
        mut b,
        mut c,
        mut d,
        mut e,
        mut f,
        mut g,
        mut h,
        mut i,
    ] = values;
    median9!(order_u16, a, b, c, d, e, f, g, h, i);
    e
}

/// The middle of nine `u8` samples, using a fixed selection network.
#[inline]
fn middle_u8(values: [u8; 9]) -> u8 {
    let [
        mut a,
        mut b,
        mut c,
        mut d,
        mut e,
        mut f,
        mut g,
        mut h,
        mut i,
    ] = values;
    median9!(order_u8, a, b, c, d, e, f, g, h, i);
    e
}

#[inline]
fn order_u16(a: &mut u16, b: &mut u16) {
    let low = (*a).min(*b);
    *b = (*a).max(*b);
    *a = low;
}

#[inline]
fn order_u8(a: &mut u8, b: &mut u8) {
    let low = (*a).min(*b);
    *b = (*a).max(*b);
    *a = low;
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn median_row_u8_scalar(top: &[u8], center: &[u8], bottom: &[u8], out: &mut [u8]) {
    for (x, dst) in out.iter_mut().enumerate() {
        *dst = middle_u8([
            top[x],
            top[x + 1],
            top[x + 2],
            center[x],
            center[x + 1],
            center[x + 2],
            bottom[x],
            bottom[x + 1],
            bottom[x + 2],
        ]);
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn median_row_u16_scalar(top: &[u16], center: &[u16], bottom: &[u16], out: &mut [u16]) {
    for (x, dst) in out.iter_mut().enumerate() {
        *dst = middle([
            top[x],
            top[x + 1],
            top[x + 2],
            center[x],
            center[x + 1],
            center[x + 2],
            bottom[x],
            bottom[x + 1],
            bottom[x + 2],
        ]);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::{middle, middle_u8};
    use std::arch::aarch64::{
        uint8x16_t, uint16x8_t, vld1q_u8, vld1q_u16, vmaxq_u8, vmaxq_u16, vminq_u8, vminq_u16,
        vst1q_u8, vst1q_u16,
    };

    #[inline]
    unsafe fn order_neon_u8(a: &mut uint8x16_t, b: &mut uint8x16_t) {
        // SAFETY: pure NEON register operations.
        unsafe {
            let low = vminq_u8(*a, *b);
            *b = vmaxq_u8(*a, *b);
            *a = low;
        }
    }

    #[inline]
    unsafe fn order_neon_u16(a: &mut uint16x8_t, b: &mut uint16x8_t) {
        // SAFETY: pure NEON register operations.
        unsafe {
            let low = vminq_u16(*a, *b);
            *b = vmaxq_u16(*a, *b);
            *a = low;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn median_row_u8(top: &[u8], center: &[u8], bottom: &[u8], out: &mut [u8]) {
        let width = out.len();
        let whole = width & !15;
        let mut x = 0;
        // SAFETY: `top`, `center`, `bottom` have length `width + 2`, so loads at `x..=x+2`
        // for `x + 16 <= width` stay in bounds.
        unsafe {
            while x < whole {
                let mut a = vld1q_u8(top.as_ptr().add(x));
                let mut b = vld1q_u8(top.as_ptr().add(x + 1));
                let mut c = vld1q_u8(top.as_ptr().add(x + 2));
                let mut d = vld1q_u8(center.as_ptr().add(x));
                let mut e = vld1q_u8(center.as_ptr().add(x + 1));
                let mut f = vld1q_u8(center.as_ptr().add(x + 2));
                let mut g = vld1q_u8(bottom.as_ptr().add(x));
                let mut h = vld1q_u8(bottom.as_ptr().add(x + 1));
                let mut i = vld1q_u8(bottom.as_ptr().add(x + 2));
                median9!(order_neon_u8, a, b, c, d, e, f, g, h, i);
                vst1q_u8(out.as_mut_ptr().add(x), e);
                x += 16;
            }
        }
        while x < width {
            out[x] = middle_u8([
                top[x],
                top[x + 1],
                top[x + 2],
                center[x],
                center[x + 1],
                center[x + 2],
                bottom[x],
                bottom[x + 1],
                bottom[x + 2],
            ]);
            x += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn median_row_u16(
        top: &[u16],
        center: &[u16],
        bottom: &[u16],
        out: &mut [u16],
    ) {
        let width = out.len();
        let whole = width & !7;
        let mut x = 0;
        // SAFETY: `&[u16]` is 2-byte aligned and rows have length `width + 2`.
        unsafe {
            while x < whole {
                let mut a = vld1q_u16(top.as_ptr().add(x));
                let mut b = vld1q_u16(top.as_ptr().add(x + 1));
                let mut c = vld1q_u16(top.as_ptr().add(x + 2));
                let mut d = vld1q_u16(center.as_ptr().add(x));
                let mut e = vld1q_u16(center.as_ptr().add(x + 1));
                let mut f = vld1q_u16(center.as_ptr().add(x + 2));
                let mut g = vld1q_u16(bottom.as_ptr().add(x));
                let mut h = vld1q_u16(bottom.as_ptr().add(x + 1));
                let mut i = vld1q_u16(bottom.as_ptr().add(x + 2));
                median9!(order_neon_u16, a, b, c, d, e, f, g, h, i);
                vst1q_u16(out.as_mut_ptr().add(x), e);
                x += 8;
            }
        }
        while x < width {
            out[x] = middle([
                top[x],
                top[x + 1],
                top[x + 2],
                center[x],
                center[x + 1],
                center[x + 2],
                bottom[x],
                bottom[x + 1],
                bottom[x + 2],
            ]);
            x += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{middle, middle_u8, order_u8, order_u16};

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn median_row_u8(top: &[u8], center: &[u8], bottom: &[u8], out: &mut [u8]) {
        let width = out.len();
        let mut x = 0;
        while x + 32 <= width {
            let mut res = [0u8; 32];
            for k in 0..32 {
                let mut a = top[x + k];
                let mut b = top[x + k + 1];
                let mut c = top[x + k + 2];
                let mut d = center[x + k];
                let mut e = center[x + k + 1];
                let mut f = center[x + k + 2];
                let mut g = bottom[x + k];
                let mut h = bottom[x + k + 1];
                let mut i = bottom[x + k + 2];
                median9!(order_u8, a, b, c, d, e, f, g, h, i);
                res[k] = e;
            }
            out[x..x + 32].copy_from_slice(&res);
            x += 32;
        }
        while x < width {
            out[x] = middle_u8([
                top[x],
                top[x + 1],
                top[x + 2],
                center[x],
                center[x + 1],
                center[x + 2],
                bottom[x],
                bottom[x + 1],
                bottom[x + 2],
            ]);
            x += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn median_row_u16(
        top: &[u16],
        center: &[u16],
        bottom: &[u16],
        out: &mut [u16],
    ) {
        let width = out.len();
        let mut x = 0;
        while x + 16 <= width {
            let mut res = [0u16; 16];
            for k in 0..16 {
                let mut a = top[x + k];
                let mut b = top[x + k + 1];
                let mut c = top[x + k + 2];
                let mut d = center[x + k];
                let mut e = center[x + k + 1];
                let mut f = center[x + k + 2];
                let mut g = bottom[x + k];
                let mut h = bottom[x + k + 1];
                let mut i = bottom[x + k + 2];
                median9!(order_u16, a, b, c, d, e, f, g, h, i);
                res[k] = e;
            }
            out[x..x + 16].copy_from_slice(&res);
            x += 16;
        }
        while x < width {
            out[x] = middle([
                top[x],
                top[x + 1],
                top[x + 2],
                center[x],
                center[x + 1],
                center[x + 2],
                bottom[x],
                bottom[x + 1],
                bottom[x + 2],
            ]);
            x += 1;
        }
    }
}

fn median_row_u8(top: &[u8], center: &[u8], bottom: &[u8], out: &mut [u8]) {
    let width = out.len();
    assert!(top.len() >= width + 2 && center.len() >= width + 2 && bottom.len() >= width + 2);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled and lengths were asserted above.
        unsafe { neon::median_row_u8(top, center, bottom, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if width >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected and lengths were asserted above.
            unsafe { x86::median_row_u8(top, center, bottom, out) };
            return;
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    median_row_u8_scalar(top, center, bottom, out);
}

fn median_row_u16(top: &[u16], center: &[u16], bottom: &[u16], out: &mut [u16]) {
    let width = out.len();
    assert!(top.len() >= width + 2 && center.len() >= width + 2 && bottom.len() >= width + 2);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled and lengths were asserted above.
        unsafe { neon::median_row_u16(top, center, bottom, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if width >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected and lengths were asserted above.
            unsafe { x86::median_row_u16(top, center, bottom, out) };
            return;
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    median_row_u16_scalar(top, center, bottom, out);
}

#[inline]
fn count_u8_row(row: &[u8], tables: &mut [[u64; BINS]; 4]) {
    let (quads, rest) = row.as_chunks::<4>();
    for q in quads {
        for (table, &value) in tables.iter_mut().zip(q) {
            let slot = &mut table[usize::from(value)];
            *slot = slot.saturating_add(1);
        }
    }
    for &value in rest {
        let slot = &mut tables[0][usize::from(value)];
        *slot = slot.saturating_add(1);
    }
}

fn merge_u8_tables(tables: &[[u64; BINS]; 4]) -> [u64; BINS] {
    let mut counts = [0u64; BINS];
    for table in tables {
        for (total, &count) in counts.iter_mut().zip(table) {
            *total = total.saturating_add(count);
        }
    }
    counts
}

fn validate_plane_length(
    data_length: usize,
    stride: usize,
    row_len: usize,
    height: usize,
) -> Option<()> {
    if row_len > stride {
        return None;
    }
    if height > 0 {
        let end = (height - 1).checked_mul(stride)?.checked_add(row_len)?;
        if end > data_length {
            return None;
        }
    }
    Some(())
}

fn pixel_count(width: usize, height: usize) -> Option<u64> {
    u64::try_from(width)
        .ok()?
        .checked_mul(u64::try_from(height).ok()?)
}

#[inline]
fn pad_edges<T: Copy>(row: &mut [T], width: usize) {
    row[0] = row[1];
    row[width + 1] = row[width];
}

fn alloc_vec<T: Clone>(length: usize, value: T) -> Option<Vec<T>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(length).ok()?;
    buf.resize(length, value);
    Some(buf)
}

fn histogram_u8_rows(
    width: usize,
    height: usize,
    mut fill_row: impl FnMut(&mut [u8], usize),
) -> Option<Histogram> {
    let total = pixel_count(width, height)?;
    if width == 0 || height == 0 {
        return Some(Histogram::from_counts([0; BINS], total));
    }
    let length = width.checked_add(2)?;
    let mut rows = [
        alloc_vec(length, 0u8)?,
        alloc_vec(length, 0u8)?,
        alloc_vec(length, 0u8)?,
    ];
    let mut out = alloc_vec(width, 0u8)?;
    let mut tables = [[0u64; BINS]; 4];

    for (index, row) in rows.iter_mut().enumerate() {
        fill_row(&mut row[1..=width], index.saturating_sub(1).min(height - 1));
        pad_edges(row, width);
    }
    for y in 0..height {
        let [top, center, bottom] = &rows;
        median_row_u8(top, center, bottom, &mut out);
        count_u8_row(&out, &mut tables);
        if y < height - 1 {
            rows.rotate_left(1);
            let last = rows.last_mut()?;
            fill_row(&mut last[1..=width], y.saturating_add(2).min(height - 1));
            pad_edges(last, width);
        }
    }
    Some(Histogram::from_counts(merge_u8_tables(&tables), total))
}

fn histogram_u16_rows(
    width: usize,
    height: usize,
    max_value: u16,
    mut fill_row: impl FnMut(&mut [u16], usize),
) -> Option<Histogram> {
    let bins = usize::from(max_value).checked_add(1)?;
    let total = pixel_count(width, height)?;
    if width == 0 || height == 0 {
        let counts = alloc_vec(bins, 0u64)?;
        return Histogram::from_counts_for_range(counts, total, max_value);
    }
    let length = width.checked_add(2)?;
    let mut rows = [
        alloc_vec(length, 0u16)?,
        alloc_vec(length, 0u16)?,
        alloc_vec(length, 0u16)?,
    ];
    let mut out = alloc_vec(width, 0u16)?;

    for (index, row) in rows.iter_mut().enumerate() {
        fill_row(&mut row[1..=width], index.saturating_sub(1).min(height - 1));
        pad_edges(row, width);
    }

    if max_value == u8::MAX as u16 {
        let mut tables = [[0u64; BINS]; 4];
        for y in 0..height {
            let [top, center, bottom] = &rows;
            median_row_u16(top, center, bottom, &mut out);
            let (quads, rest) = out.as_chunks::<4>();
            for q in quads {
                for (table, &value) in tables.iter_mut().zip(q) {
                    let slot = &mut table[usize::from(value)];
                    *slot = slot.saturating_add(1);
                }
            }
            for &value in rest {
                let slot = &mut tables[0][usize::from(value)];
                *slot = slot.saturating_add(1);
            }
            if y < height - 1 {
                rows.rotate_left(1);
                let last = rows.last_mut()?;
                fill_row(&mut last[1..=width], y.saturating_add(2).min(height - 1));
                pad_edges(last, width);
            }
        }
        return Some(Histogram::from_counts(merge_u8_tables(&tables), total));
    }

    let mut counts = alloc_vec(bins, 0u64)?;
    for y in 0..height {
        let [top, center, bottom] = &rows;
        median_row_u16(top, center, bottom, &mut out);
        for &value in &out {
            let count = counts.get_mut(usize::from(value))?;
            *count = count.saturating_add(1);
        }
        if y < height - 1 {
            rows.rotate_left(1);
            let last = rows.last_mut()?;
            fill_row(&mut last[1..=width], y.saturating_add(2).min(height - 1));
            pad_edges(last, width);
        }
    }
    Histogram::from_counts_for_range(counts, total, max_value)
}

/// Counts median-filtered samples while retaining only three padded luma rows.
/// The callback reads native luma, before any median is applied.
#[must_use]
pub fn histogram(
    width: usize,
    height: usize,
    max_value: u16,
    mut sample: impl FnMut(usize, usize) -> u16,
) -> Option<Histogram> {
    histogram_u16_rows(width, height, max_value, |dst, y| {
        for (x, slot) in dst.iter_mut().enumerate() {
            *slot = sample(x, y).min(max_value);
        }
    })
}

/// Counts 3x3 median-filtered samples of a strided 8-bit gray plane.
#[must_use]
pub fn from_plane(data: &[u8], stride: usize, width: usize, height: usize) -> Option<Histogram> {
    validate_plane_length(data.len(), stride, width, height)?;
    histogram_u8_rows(width, height, |dst, y| {
        let start = y * stride;
        dst.copy_from_slice(&data[start..start + width]);
    })
}

/// Counts 3x3 median-filtered BT.709 luma of an interleaved 8-bit RGB plane.
#[must_use]
pub fn from_rgb_interleaved(
    data: &[u8],
    stride: usize,
    width: usize,
    height: usize,
) -> Option<Histogram> {
    let row_bytes = width.checked_mul(3)?;
    validate_plane_length(data.len(), stride, row_bytes, height)?;
    histogram_u8_rows(width, height, |dst, y| {
        let start = y * stride;
        luma::rows_rgb_u8(&data[start..start + row_bytes], dst);
    })
}

/// Counts 3x3 median-filtered samples of a strided native 16-bit gray plane.
///
/// `stride` is measured in `u16` elements per row.
#[must_use]
pub fn from_u16_plane(
    data: &[u16],
    stride: usize,
    width: usize,
    height: usize,
    max_value: u16,
) -> Option<Histogram> {
    validate_plane_length(data.len(), stride, width, height)?;
    histogram_u16_rows(width, height, max_value, |dst, y| {
        let start = y * stride;
        for (slot, &sample) in dst.iter_mut().zip(&data[start..start + width]) {
            *slot = sample.min(max_value);
        }
    })
}

/// Counts 3x3 median-filtered BT.709 luma of an interleaved native 16-bit RGB plane.
///
/// `stride` is measured in `u16` elements per row.
#[must_use]
pub fn from_rgb_u16_interleaved(
    data: &[u16],
    stride: usize,
    width: usize,
    height: usize,
    max_value: u16,
) -> Option<Histogram> {
    let row_samples = width.checked_mul(3)?;
    validate_plane_length(data.len(), stride, row_samples, height)?;
    histogram_u16_rows(width, height, max_value, |dst, y| {
        let start = y * stride;
        luma::rows_rgb_u16(&data[start..start + row_samples], dst);
        for slot in dst.iter_mut() {
            *slot = (*slot).min(max_value);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_histogram(
        width: usize,
        height: usize,
        max_value: u16,
        mut sample: impl FnMut(usize, usize) -> u16,
    ) -> Histogram {
        let mut counts = vec![0u64; usize::from(max_value) + 1];
        for y in 0..height {
            for x in 0..width {
                let mut win = [0u16; 9];
                let mut idx = 0;
                for dy in -1isize..=1 {
                    let sy = (y as isize + dy).clamp(0, height as isize - 1) as usize;
                    for dx in -1isize..=1 {
                        let sx = (x as isize + dx).clamp(0, width as isize - 1) as usize;
                        win[idx] = sample(sx, sy).min(max_value);
                        idx += 1;
                    }
                }
                win.sort_unstable();
                counts[usize::from(win[4])] += 1;
            }
        }
        Histogram::from_counts_for_range(counts, (width * height) as u64, max_value).unwrap()
    }

    #[test]
    fn selection_network_matches_sorted_windows() {
        // Binary windows cover every ordering relevant to a selection network.
        for bits in 0u16..512 {
            let values = std::array::from_fn(|index| (bits >> index) & 1);
            let mut sorted = values;
            sorted.sort_unstable();
            assert_eq!(middle(values), sorted[4]);
            assert_eq!(middle_u8(values.map(|v| v as u8)), sorted[4] as u8);
        }
        let mut seed = 12345u32;
        for _ in 0..10000 {
            let values = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as u16
            });
            let mut sorted = values;
            sorted.sort_unstable();
            assert_eq!(middle(values), sorted[4]);
            let bytes = values.map(|v| v as u8);
            let mut sorted_bytes = bytes;
            sorted_bytes.sort_unstable();
            assert_eq!(middle_u8(bytes), sorted_bytes[4]);
        }
    }

    #[test]
    fn slice_readers_match_reference_across_shapes_and_strides() {
        let mut seed = 0x5eed_cafe_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for width in [0usize, 1, 2, 7, 15, 16, 17, 31, 32, 33, 67] {
            for height in [0usize, 1, 2, 3, 9] {
                let stride8 = width + 5;
                let rgb_stride8 = width * 3 + 4;
                let stride16 = width + 3;
                let rgb_stride16 = width * 3 + 2;
                let max_val = 1023u16;

                let mut gray8 = vec![0xEEu8; stride8 * height];
                let mut rgb8 = vec![0xDDu8; rgb_stride8 * height];
                let mut gray16 = vec![0xFFF1u16; stride16 * height];
                let mut rgb16 = vec![0xFFF2u16; rgb_stride16 * height];

                for y in 0..height {
                    for x in 0..width {
                        gray8[y * stride8 + x] = next() as u8;
                        let r = next() as u8;
                        let g = next() as u8;
                        let b = next() as u8;
                        let base = y * rgb_stride8 + x * 3;
                        rgb8[base..base + 3].copy_from_slice(&[r, g, b]);

                        gray16[y * stride16 + x] = (next() % 1200) as u16;
                        let r16 = (next() % 1200) as u16;
                        let g16 = (next() % 1200) as u16;
                        let b16 = (next() % 1200) as u16;
                        let base16 = y * rgb_stride16 + x * 3;
                        rgb16[base16..base16 + 3].copy_from_slice(&[r16, g16, b16]);
                    }
                }

                let want_g8 =
                    reference_histogram(width, height, 255, |x, y| gray8[y * stride8 + x].into());
                let got_g8 = from_plane(&gray8, stride8, width, height).unwrap();
                assert_eq!(got_g8.counts(), want_g8.counts(), "g8 {width}x{height}");
                assert_eq!(got_g8.total_pixels(), (width * height) as u64);

                let want_r8 = reference_histogram(width, height, 255, |x, y| {
                    let b = y * rgb_stride8 + x * 3;
                    luma::luma(rgb8[b], rgb8[b + 1], rgb8[b + 2]).into()
                });
                let got_r8 = from_rgb_interleaved(&rgb8, rgb_stride8, width, height).unwrap();
                assert_eq!(got_r8.counts(), want_r8.counts(), "r8 {width}x{height}");

                let want_g16 =
                    reference_histogram(width, height, max_val, |x, y| gray16[y * stride16 + x]);
                let got_g16 = from_u16_plane(&gray16, stride16, width, height, max_val).unwrap();
                assert_eq!(got_g16.counts(), want_g16.counts(), "g16 {width}x{height}");

                let want_r16 = reference_histogram(width, height, max_val, |x, y| {
                    let b = y * rgb_stride16 + x * 3;
                    luma::luma_u16(rgb16[b], rgb16[b + 1], rgb16[b + 2])
                });
                let got_r16 =
                    from_rgb_u16_interleaved(&rgb16, rgb_stride16, width, height, max_val).unwrap();
                assert_eq!(got_r16.counts(), want_r16.counts(), "r16 {width}x{height}");

                let got_cb = histogram(width, height, 255, |x, y| gray8[y * stride8 + x].into())
                    .unwrap();
                assert_eq!(got_cb.counts(), want_g8.counts(), "cb {width}x{height}");
            }
        }
    }

    #[test]
    fn empty_and_overflowing_geometry_are_total() {
        assert_eq!(
            histogram(0, 9, 255, |_, _| panic!("empty"))
                .expect("empty")
                .total_pixels(),
            0
        );
        assert!(histogram(usize::MAX, 2, 255, |_, _| 0).is_none());
        assert!(from_plane(&[0; 7], 8, 8, 1).is_none());
        assert!(from_rgb_interleaved(&[0; 23], 24, 8, 1).is_none());
        assert!(from_u16_plane(&[0; 7], 8, 8, 1, 1023).is_none());
        assert!(from_rgb_u16_interleaved(&[0; 23], 24, 8, 1, 1023).is_none());
    }
}
