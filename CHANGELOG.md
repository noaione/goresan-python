# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/), and the
project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Classify pages with OGSOX v2 by loading an `ogsox-v2.mclrpack` file, packed
  with `repack.py --model ogsox-v2`. `Model.detect` returns an
  `OgsoxV2Prediction` with `fold_scores`. JPEG chroma noise is answered as gray
  without running the model, and gray art on evenly tinted paper is reported as
  `tinted_gray` instead of color. It runs on the CPU only.

### Changed

- OGSOX v2 detection is much faster on large pages: non-overlapping 256 px
  primary tiles with an exact overlapping re-check near the decision and tint
  boundaries, dynamic per-row INT8 residual and stage-projection kernels on
  aarch64 dotprod CPUs and on x86-64 CPUs with AVX2 and FMA, faster with
  AVX-512 VNNI, INT16 stem projections, fixed-point Q2.13 pixel stems on aarch64,
  a turbo-only early exit for clear color and gray pages, and a tile budget for
  pages with more than 80 non-solid tiles. `score()` and `tile_features()` keep
  the exact float32 overlapping result; clear early-exit pages report
  `score` and `fold_scores` near ±1 with full confidence.
- Spread detection takes post-processor's calibration and rejects more false
  spreads:
  - a seam is rejected when a straight panel frame runs along either inner
    margin (`"panel border near inner edge"`).
  - a seam is rejected when it is too flat or uniform, such as a screentone
    margin (`DetectionParams.min_macro_std`, default 6).
  - a seam is rejected when its detail does not correlate
    (`DetectionParams.min_corr`, default 0.25). Densely hatched seams that
    line up overall are still accepted.
  - the distinctiveness test keeps the columns the seam was matched on, so a
    1 px white gutter no longer lets blank pages beat a real spread.
  - when most spreads in a book start on one page parity, a spread on the
    other parity must pass the strict rule.
- Low-resolution pages (shorter than 1200 px) get a fairer `seam_ratio`.
- `EdgeFeatures` gains `left_has_panel_border` and `right_has_panel_border`,
  and its pickles carry them. Caches from older versions, `genga-panel` and
  `mangaspreads` still load, with both flags off, so they skip the
  panel-border check. Recompute them to get it.
- `SeamScore` gains `trim_left` and `trim_right`.
- Spread detection reads RGB and RGBA pages as BT.709 luma, like every other
  filter, instead of BT.601. Recompute cached features of colour pages.

### Fixed

- The Vulkan histogram reads RGB as BT.709 luma, like the CPU. It still used
  BT.601, so peaks, levels and posterize on RGB frames differed between the two.

### Build

- Bump `lzma-rust2` to `0.27.0`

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
