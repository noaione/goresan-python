# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/), and the
project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

Nothing yet.

## [0.0.4] - 2026-12-17

### Changed

- OGSOV color detection is about four times faster on aarch64, with identical
  results.
- OGSOX color detection is about 10% faster, with identical results.
- Color detection splits RGB and RGBA pages with AVX2 on x86-64, which cuts
  about 2.8 ms from every 2000x1404 page for both models.
- OGSOX sums each tile's chroma exactly instead of in float32.  A flat colour
  area no longer decides the page by rounding: before, `(8, 252, 48)` beside
  gray screentone scored +5 and `(9, 252, 48)` scored -4.5.  Scores on real
  pages move by less than 0.01, and OGSOX costs about 15% more time.  The
  Vulkan path still sums in float32 and can differ slightly from the CPU.

## [0.0.3] - 2026-12-14

### Added

- Find the size an upscaled page was resized from with `goresan.unsize`. It
  reads gray, RGB and YUV buffers, including `float32`, and `gambaran.Image`
  objects. Choose the scoring with `unsize.Method`: `sign` (default) or
  `magnitude`.

### Changed

- Release wheels now include Vulkan support.
- Leveling code now use BT.709 weights for RGB images, which should be more
  accurate for most images.

## [0.0.2] - 2026-12-08

### Added

- Pass `gambaran.Image` objects directly, in any mode. Filters and Vulkan
  downloads return a copy with the same metadata, and the bit depth is read from
  the image. This needs `gambaran.Image.with_planes` and `with_palette`. Alpha
  is kept, YUV and Lab images have only their luma or lightness changed, and
  `levels` and `posterize` edit a palette in place. CMYK and XYZ images, and
  deblurred palette images, are returned as RGB(A).
- `deblur.Method` names the deblur methods. The integers 0 and 1 still work.

### Changed

- **Breaking:** the project is now `goresan`. Install `goresan` and import
  `goresan` in place of `genga-panel` and `genga_panel`. `spreads.load_features`
  still reads feature caches written by `genga-panel`.
- Color detection on x86-64 now uses AVX2 or AVX-512 when the CPU supports
  them, selected at run time. Earlier builds always ran the scalar code.

## [0.0.1] - 2026-12-07

### Added

- Detect spreads and score seams from decoded pages with `genga_panel.spreads`.
  Reuse cached edge features, including caches from `mangaspreads`.
- Load OGSOV and OGSOX from `.mclrpack` files through `genga_panel.color`
  and classify decoded RGB and RGBA pages, including Vulkan frames in
  builds with the `vulkan` feature.
- Find page and book peaks with `genga_panel.peaks` and analyze gray shades with
  `genga_panel.gray_shades`.
- Adjust levels, posterize, and deblur decoded pages with `genga_panel.levels`,
  `genga_panel.posterize`, and `genga_panel.deblur`.
- Analyze peaks and gray shades and chain integer levels, both posterization
  methods, and both deblur methods on a Vulkan device in builds with the
  `vulkan` feature. Deblur also accepts device-resident float32 frames.
- Select posterization with `posterize.Method.EVENLY_SPACED` or
  `posterize.Method.LLOYD_MAX`.
