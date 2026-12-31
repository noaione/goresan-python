//! Fast raw-pixel scans used before the stem or network runs.

/// Whether a 256x256 tile is one solid colour, ignoring alpha.
pub(super) fn is_tile_solid_rgb(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
) -> Option<[u8; 3]> {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        // SAFETY: caller guarantees the tile is inside the padded page.
        return unsafe { neon::is_tile_solid_rgb(pixels, width, channels, x, y) };
    }
    is_tile_solid_rgb_scalar(pixels, width, channels, x, y)
}

/// Largest `max(R,G,B) - min(R,G,B)` over a 256x256 RGB/RGBA tile.
pub(super) fn tile_max_chroma_rgb(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
) -> u8 {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        // SAFETY: caller guarantees the tile is inside the padded page.
        return unsafe { neon::tile_max_chroma_rgb(pixels, width, channels, x, y) };
    }
    tile_max_chroma_rgb_scalar(pixels, width, channels, x, y)
}

const TILE: usize = 256;

fn is_tile_solid_rgb_scalar(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
) -> Option<[u8; 3]> {
    let row_bytes = width * channels;
    let first = &pixels[y * row_bytes + x * channels..][..3];
    let color = [first[0], first[1], first[2]];
    for row in y..y + TILE {
        let start = row * row_bytes + x * channels;
        let slice = &pixels[start..start + TILE * channels];
        if slice
            .chunks_exact(channels)
            .any(|pixel| pixel[..3] != color)
        {
            return None;
        }
    }
    Some(color)
}

fn tile_max_chroma_rgb_scalar(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
) -> u8 {
    let row_bytes = width * channels;
    let mut max_chroma = 0u8;
    for row in y..y + TILE {
        let start = row * row_bytes + x * channels;
        for pixel in pixels[start..start + TILE * channels].chunks_exact(channels) {
            let [r, g, b] = [pixel[0], pixel[1], pixel[2]];
            let spread = r.max(g).max(b) - r.min(g).min(b);
            max_chroma = max_chroma.max(spread);
        }
    }
    max_chroma
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::TILE;

    #[inline(always)]
    unsafe fn load3(row: *const u8, channels: usize) -> [uint8x16_t; 3] {
        unsafe {
            if channels == 3 {
                let p = vld3q_u8(row);
                [p.0, p.1, p.2]
            } else {
                let p = vld4q_u8(row);
                [p.0, p.1, p.2]
            }
        }
    }

    /// # Safety
    /// Caller guarantees the tile is inside `pixels` and `channels` is 3 or 4.
    pub(super) unsafe fn is_tile_solid_rgb(
        pixels: &[u8],
        width: usize,
        channels: usize,
        x: usize,
        y: usize,
    ) -> Option<[u8; 3]> {
        let row_bytes = width * channels;
        let start = y * row_bytes + x * channels;
        let color = [pixels[start], pixels[start + 1], pixels[start + 2]];
        let [red, green, blue] = color.map(|v| unsafe { vdupq_n_u8(v) });
        for row in 0..TILE {
            let mut ptr = unsafe { pixels.as_ptr().add((y + row) * row_bytes + x * channels) };
            for _ in 0..TILE / 16 {
                let [r, g, b] = unsafe { load3(ptr, channels) };
                let eq = unsafe {
                    vandq_u8(
                        vandq_u8(vceqq_u8(r, red), vceqq_u8(g, green)),
                        vceqq_u8(b, blue),
                    )
                };
                if unsafe { vminvq_u8(eq) } != 0xff {
                    return None;
                }
                ptr = unsafe { ptr.add(16 * channels) };
            }
        }
        Some(color)
    }

    /// # Safety
    /// Caller guarantees the tile is inside `pixels` and `channels` is 3 or 4.
    pub(super) unsafe fn tile_max_chroma_rgb(
        pixels: &[u8],
        width: usize,
        channels: usize,
        x: usize,
        y: usize,
    ) -> u8 {
        let row_bytes = width * channels;
        let mut max_spread = unsafe { vdupq_n_u8(0) };
        for row in 0..TILE {
            let mut ptr = unsafe { pixels.as_ptr().add((y + row) * row_bytes + x * channels) };
            for _ in 0..TILE / 16 {
                let [r, g, b] = unsafe { load3(ptr, channels) };
                let high = unsafe { vmaxq_u8(vmaxq_u8(r, g), b) };
                let low = unsafe { vminq_u8(vminq_u8(r, g), b) };
                max_spread = unsafe { vmaxq_u8(max_spread, vsubq_u8(high, low)) };
                ptr = unsafe { ptr.add(16 * channels) };
            }
        }
        unsafe { vmaxvq_u8(max_spread) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_scans_match_simd_around_edges_and_alpha() {
        for channels in [3usize, 4] {
            let (width, height) = (256, 256);
            let mut pixels = vec![0u8; width * height * channels];
            // A solid RGBA tile: alpha changes must not break solidity.
            for (i, px) in pixels.chunks_exact_mut(channels).enumerate() {
                px[..3].copy_from_slice(&[30, 40, 50]);
                if channels == 4 {
                    px[3] = (i % 251) as u8;
                }
            }
            let solid = is_tile_solid_rgb_scalar(&pixels, width, channels, 0, 0);
            assert_eq!(solid, Some([30, 40, 50]));
            assert_eq!(is_tile_solid_rgb(&pixels, width, channels, 0, 0), solid);
            assert_eq!(
                tile_max_chroma_rgb_scalar(&pixels, width, channels, 0, 0),
                20
            );
            assert_eq!(tile_max_chroma_rgb(&pixels, width, channels, 0, 0), 20);

            // One odd pixel at the last corner.
            let last = ((height - 1) * width + width - 1) * channels;
            pixels[last] = 200;
            assert_eq!(
                is_tile_solid_rgb_scalar(&pixels, width, channels, 0, 0),
                None
            );
            assert_eq!(is_tile_solid_rgb(&pixels, width, channels, 0, 0), None);
            let expected = tile_max_chroma_rgb_scalar(&pixels, width, channels, 0, 0);
            assert_eq!(
                tile_max_chroma_rgb(&pixels, width, channels, 0, 0),
                expected
            );
        }
    }
}
