//! Fast raw-pixel scans used before the stem or network runs.

/// Solidity and peak chroma of a `256x256` tile, computed in one pixel pass.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct TileScan {
    /// The tile colour when every pixel is identical, ignoring alpha.
    pub solid: Option<[u8; 3]>,
    /// Largest `max(R,G,B) - min(R,G,B)` over the tile.
    pub max_chroma: u8,
}

/// Scan a tile once for its solid colour and peak chroma.
pub(super) fn tile_scan(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
) -> TileScan {
    #[cfg(target_arch = "aarch64")]
    if channels == 3 || channels == 4 {
        // SAFETY: caller guarantees the tile is inside the padded page.
        return unsafe { neon::tile_scan(pixels, width, channels, x, y) };
    }
    #[cfg(target_arch = "x86_64")]
    if (channels == 3 || channels == 4) && is_x86_feature_detected!("avx2") {
        let row_bytes = width * channels;
        let tile = &pixels[y * row_bytes + x * channels..];
        assert!(tile.len() >= (TILE - 1) * row_bytes + TILE * channels);
        // SAFETY: AVX2 was detected and the tile is inside `pixels`.
        let (max_chroma, solid) = unsafe {
            super::simd::avx2::spread_and_solid(tile.as_ptr(), row_bytes, channels, TILE, TILE)
        };
        return TileScan {
            solid: solid.then_some([tile[0], tile[1], tile[2]]),
            max_chroma,
        };
    }
    tile_scan_scalar(pixels, width, channels, x, y)
}

/// The colour of a tile whose pixels are all the same, found by comparing rows
/// as bytes.  Stops at the first row that differs, and misses RGBA tiles whose
/// alpha varies.
pub(super) fn solid_color(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
) -> Option<[u8; 3]> {
    let row = |dy: usize| &pixels[((y + dy) * width + x) * channels..][..TILE * channels];
    let first = row(0);
    // Each pixel equals the one before it.
    let flat = first[channels..] == first[..first.len() - channels];
    (flat && (1..TILE).all(|dy| row(dy) == first)).then(|| [first[0], first[1], first[2]])
}

const TILE: usize = 256;

pub(super) fn tile_scan_scalar(
    pixels: &[u8],
    width: usize,
    channels: usize,
    x: usize,
    y: usize,
) -> TileScan {
    let row_bytes = width * channels;
    let first = &pixels[y * row_bytes + x * channels..][..3];
    let color = [first[0], first[1], first[2]];
    let mut solid = true;
    let mut max_chroma = 0u8;
    for row in y..y + TILE {
        let start = row * row_bytes + x * channels;
        for pixel in pixels[start..start + TILE * channels].chunks_exact(channels) {
            let [r, g, b] = [pixel[0], pixel[1], pixel[2]];
            if solid && [r, g, b] != color {
                solid = false;
            }
            let spread = r.max(g).max(b) - r.min(g).min(b);
            max_chroma = max_chroma.max(spread);
        }
    }
    TileScan {
        solid: solid.then_some(color),
        max_chroma,
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use super::{TILE, TileScan};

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
    pub(super) unsafe fn tile_scan(
        pixels: &[u8],
        width: usize,
        channels: usize,
        x: usize,
        y: usize,
    ) -> TileScan {
        let row_bytes = width * channels;
        let start = y * row_bytes + x * channels;
        let color = [pixels[start], pixels[start + 1], pixels[start + 2]];
        let [red, green, blue] = color.map(|v| unsafe { vdupq_n_u8(v) });
        let mut solid = true;
        let mut max_spread = unsafe { vdupq_n_u8(0) };
        for row in 0..TILE {
            let mut ptr = unsafe { pixels.as_ptr().add((y + row) * row_bytes + x * channels) };
            for _ in 0..TILE / 16 {
                let [r, g, b] = unsafe { load3(ptr, channels) };
                if solid {
                    let eq = unsafe {
                        vandq_u8(
                            vandq_u8(vceqq_u8(r, red), vceqq_u8(g, green)),
                            vceqq_u8(b, blue),
                        )
                    };
                    if unsafe { vminvq_u8(eq) } != 0xff {
                        solid = false;
                    }
                }
                let high = unsafe { vmaxq_u8(vmaxq_u8(r, g), b) };
                let low = unsafe { vminq_u8(vminq_u8(r, g), b) };
                max_spread = unsafe { vmaxq_u8(max_spread, vsubq_u8(high, low)) };
                ptr = unsafe { ptr.add(16 * channels) };
            }
        }
        TileScan {
            solid: solid.then_some(color),
            max_chroma: unsafe { vmaxvq_u8(max_spread) },
        }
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
            for (i, px) in pixels.chunks_exact_mut(channels).enumerate() {
                px[..3].copy_from_slice(&[30, 40, 50]);
                if channels == 4 {
                    px[3] = (i % 251) as u8;
                }
            }
            let solid = TileScan {
                solid: Some([30, 40, 50]),
                max_chroma: 20,
            };
            assert_eq!(tile_scan_scalar(&pixels, width, channels, 0, 0), solid);
            assert_eq!(tile_scan(&pixels, width, channels, 0, 0), solid);
            let color = solid.solid.filter(|_| channels == 3);
            assert_eq!(solid_color(&pixels, width, channels, 0, 0), color);

            let last = ((height - 1) * width + width - 1) * channels;
            pixels[last] = 200;
            let expected = tile_scan_scalar(&pixels, width, channels, 0, 0);
            assert_eq!(expected.solid, None);
            assert_eq!(solid_color(&pixels, width, channels, 0, 0), None);
            assert_eq!(tile_scan(&pixels, width, channels, 0, 0), expected);
        }
    }
}
