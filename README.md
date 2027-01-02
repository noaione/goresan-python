# goresan

![rust powered](https://img.shields.io/badge/_-rust_powered-%23F74C00?logo=rust&labelColor=%23000)
![python minimum](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fnoaione%2Fgoresan-python%2Frefs%2Fheads%2Fmaster%2Fcrates%2Fgoresan%2Fpyproject.toml)
![version](https://img.shields.io/endpoint?url=https%3A%2F%2Fpypi.serik.at%2Fapi%2Fbadges%2Fversion%2Fgoresan)
[![License](https://img.shields.io/github/license/noaione/goresan-python)](https://github.com/noaione/goresan-python/blob/master/LICENSE)
[![CI](https://github.com/noaione/goresan-python/actions/workflows/ci.yml/badge.svg)](https://github.com/noaione/goresan-python/actions/workflows/ci.yml)

Rust-powered tools for analyzing and processing decoded manga pages in Python.
The Python distribution and import are both `goresan`.

`goresan` works directly on decoded pixel buffers (such as NumPy arrays or
`gambaran.Image` objects) without handling file I/O itself, and optionally
supports Vulkan compute acceleration.

> **serik.at image toolkit**
>
> part of the `serik.at image toolkit`:
> - [gambaran](https://github.com/noaione/gambaran-python) — image decoding, conversion, resizing, colour management, and HDR mapping
> - [goresan](https://github.com/noaione/goresan-python) *(this project)* — manga page analysis, filtering, and optional Vulkan acceleration
> - [pemulih-gambar-rt](https://github.com/noaione/pemulih-gambar-rt) — upscaling and restoration inference with CUDA/HIP/Vulkan backends
> - [cetak-buku](https://github.com/noaione/cetak-buku) — EPUB pages to images, for manga and novels
> - [lukisan](https://github.com/noaione/lukisan-python) — still-image encoding, optimization, and SSIMULACRA2 scoring
> - [prasasti-gambar](https://github.com/noaione/prasasti-gambar) — (*experimental*) exiftool-like image metadata reader and writer in pure Rust

## Installation

`goresan` requires Python 3.12 or newer (including free-threaded CPython 3.14t
and 3.15+) and is published to the `serik.at` package index:

```sh
pip install --index-url https://pypi.serik.at/simple/ goresan
```

To install the optional `numpy` and `pillow` dependencies:

```sh
pip install --index-url https://pypi.serik.at/simple/ "goresan[pillow]"
```

### Building from source

Build a wheel locally with `maturin`:

```sh
maturin build --release --locked --manifest-path crates/goresan/Cargo.toml
```

Published wheels include Vulkan support. To include it in a source build,
enable the `vulkan` Cargo feature:

```sh
maturin build --release --locked --features vulkan \
  --manifest-path crates/goresan/Cargo.toml
```

## Modules

| Module | Purpose |
| --- | --- |
| `goresan.spreads` | Detect two-page spreads and score seams |
| `goresan.color` | Classify color vs. grayscale pages using `.mclrpack` models |
| `goresan.peaks` | Measure black/white peaks and resolve book-wide fallbacks |
| `goresan.gray_shades` | Measure significant gray shades and their page share |
| `goresan.levels` | Adjust black point, white point, and gamma |
| `goresan.posterize` | Reduce tonal levels (`EVENLY_SPACED` or `LLOYD_MAX`) |
| `goresan.deblur` | Restore sharpness via deconvolution or edge-masked sharpening |
| `goresan.unsize` | Find the size an upscaled page was resized from |
| `goresan.gpu` | Manage Vulkan devices and device-resident frames |

## Spread detection

Pass decoded `uint8` buffers shaped `(H, W)` or `(H, W, 1 | 3 | 4)` keyed by
page number to `spreads.detect_spreads`:

```python
from goresan import spreads

matches = spreads.detect_spreads({1: first_page, 2: second_page}, rtl=True)
for match in matches:
    print(match.first, match.second, match.score.reason if match.score else "forced")
```

- **Large books**: Use `spreads.edge_features` or `spreads.compute_features`
  with `spreads.detect_from_features` to keep only compact edge bands in memory
  instead of full page pixel buffers.
- **Single-pair scoring**: Use `spreads.score_seam(left, right)` to score one
  pair directly, and pass `spreads.DetectionParams(...)` to customize thresholds.
- **Existing caches**: Pass an open binary file to `spreads.load_features(file)`
  to load pickled `EdgeFeatures` or page-keyed caches written by `goresan`,
  `genga-panel`, or `mangaspreads`.

## Color detection

Load an OGSOV, OGSOX or OGSOX v2 `.mclrpack` file explicitly with `color.load_model()`
and pass decoded `uint8` RGB `(H, W, 3)` or RGBA `(H, W, 4)` buffers (alpha is
ignored):

```python
from goresan import color

model = color.load_model("ogsov-v1.mclrpack")
prediction = model.detect(first_page)
print(prediction.is_color, prediction.score, prediction.confidence)
```

- `OgsovPrediction` also exposes per-classifier `probabilities` alongside
  `score`, `is_color`, `confidence`, and `fast_gray`.
- `OgsoxPrediction` exposes `score`, `is_color`, `confidence`, and `fast_gray`.
- `ogsox-v2.mclrpack` returns an `OgsoxV2Prediction`, which adds `fold_scores`
  and `tinted_gray`. Its `score` is in `[-1, 1]` and color starts near `-0.8`,
  so read `is_color` instead of the sign. Two pixel checks surround the model:
  - `fast_gray` also covers pages whose channels differ by JPEG noise only.
  - `tinted_gray` marks gray art on evenly tinted paper that the model saw as
    color. `is_color` is then false, and `score` and `confidence` still
    describe the overruled verdict.
  - Clear pages may exit from a cheap early check and report a `score` near
    ±1 with confidence 100; borderline pages re-run the full exact model.
- Model packs are kept separate from wheels. See the
  [model packing pattern](https://github.com/noaione/goresan-python/blob/master/crates/mangacolor/MODELS.md)
  for source files, repacking, and the binary layout.

## Image analysis and filters

```python
from goresan import deblur, gray_shades, levels, peaks, posterize

stats = peaks.analyze(page)
leveled = levels.apply(page, stats=stats, auto_gamma=True)
shades = gray_shades.analyze(leveled)
reduced = posterize.apply(leveled, shades=shades, method=posterize.Method.LLOYD_MAX)
sharp = deblur.apply(leveled, method=deblur.Method.EDGE_SHARPEN)
```

### Supported buffer formats

- **Layouts**: Gray `(height, width)` or `(height, width, 1)`, RGB
  `(height, width, 3)`, or planar YUV as a 3-tuple `(y, u, v)` of
  single-channel buffers.
- **Sample types**:
  - `uint8` implies 8-bit samples.
  - `uint16` requires `bit_depth=9` through `bit_depth=16`.
  - `float32` (omit `bit_depth`) is supported by `levels` (Gray and RGB) and
    `deblur` (Gray, RGB, and YUV).
- **Return values**: Filters return read-only `memoryview` objects matching the
  input shape and sample type (or a tuple of three `memoryview`s for YUV).

### Workflow notes

- **Book-wide peak fallback**: Run `peaks.resolve_book(stats)` on per-page
  `peaks.analyze` results. Each corrected `PeakStats` copy reports
  `book_peak_used` and `level_eligible`; apply `levels.apply` only to eligible
  pages when using book fallback.
- **Posterization**: Pass `bits=4` to `posterize.apply` for a fixed depth, or
  pass `shades` from `gray_shades.analyze` to infer the depth. Use
  `posterize.Method.EVENLY_SPACED` for uniform spacing or
  `posterize.Method.LLOYD_MAX` to fit levels to the input histogram.
- **Deblurring**: Choose `deblur.Method.DECONVOLUTION` (default strength
  `0.65`) or `deblur.Method.EDGE_SHARPEN` (default strength `0.85`).

## Resolution detection

```python
from goresan import unsize

found = unsize.detect(page)
best = found.widths[0], found.heights[0]
for result in found.widths:
    print(result.size, result.confidence)
```

`unsize.detect` takes a 2D DCT of the page and scores the spectrum around each
candidate size, which is where resampling leaves a mirror. Each axis gets its
candidates in confidence order, and the page's own size comes last with a
confidence of `-1`. A page that was not upscaled has no candidate above the
threshold, so only its own size is listed.

- **Options**: `method` (`unsize.Method.SIGN`, the default, or
  `unsize.Method.MAGNITUDE`, or either name) picks how candidates are scored.
  `sign` counts flipped signs; `magnitude` also requires the flipped pair to
  have similar magnitudes. `range` (default `12`) is how many neighboring
  coefficients are compared on each side. `threshold` drops weaker candidates
  and defaults to the method's own (`0.55` for `sign`, `0.40` for
  `magnitude`). `threads` (default `0`, all cores) caps the worker threads.
- **Input**: the formats under [Supported buffer formats](#supported-buffer-formats),
  including `float32`. RGB pages are reduced to luma.
- **Accuracy**: it works best on pages close to the source. Compression,
  filtering and neural upscalers hide the resampling. If a page may have been
  resized in linear light, convert it to linear light before detecting.

## Using with `gambaran`

`gambaran` is not installed as a dependency of `goresan`, but if you use it,
you can pass a `gambaran.Image` directly wherever a buffer is accepted. Its bit
depth is read from the image, and filters return a copy of it with the filtered
samples and the same metadata. This needs a `gambaran` with
`Image.with_planes`, `Image.with_palette`, and depth conversion for `LAB`.

```python
import gambaran
from goresan import levels, peaks

page = gambaran.open("page.png")
stats = peaks.analyze(page)
leveled = levels.apply(page, stats=stats, auto_gamma=True)  # returns a gambaran.Image
```

Every mode works with every operation:

| Image | `levels`, `posterize`, `deblur` | `peaks`, `gray_shades` |
| --- | --- | --- |
| `L`, `RGB` | Filtered as they are | Luma |
| `LA`, `RGBA` | Colour is filtered, alpha is kept | Alpha is ignored |
| `P` | `levels` and `posterize` edit the palette; `deblur` **returns RGB(A)** | Of the pixels it shows |
| `LAB`, `LABA` | Only L changes; a, b, and alpha are kept | L channel |
| `CMYK`, `XYZ` | Converted first; **the result is RGB(A)** | Of the converted image |
| `YUV`, `YUVA` | Only Y changes; chroma and alpha are kept | Y plane |
| Float (`F`, 32-bit) | The result stays float | At 16 bits |

- `CMYK` and `XYZ` are converted to sRGB with their ICC profile. Without one,
  `CMYK` uses `gambaran`'s plain formula and `XYZ` is refused.
- For `LAB`, endpoints and peak statistics are in L values, which are not the
  same as sRGB gray values.
- `spreads` and color detection convert `LAB` to sRGB, reading it as D50 Lab
  when it has no profile.
- Limited-range YUV, as lossy WebP decodes, is converted to full range first, and
  the result is full range.
- `levels` with fixed endpoints and `deblur` run on float samples. `posterize`
  and `levels` with `stats` run at 16 bits, which clips values outside 0 to 1.
- `spreads` and color detection convert any image to 8 bits themselves. Spread
  detection lays alpha over white; color detection ignores it. Float samples are
  not gamma encoded for them.

`Device.upload()` takes the same images and `Device.download()` returns one. A
`P` image is uploaded as its pixels, so it comes back as RGB(A). The GPU's own
format limits still apply: a float frame only supports `deblur`, and
color detection needs an 8-bit RGB frame. In those cases pass the image itself,
or upload `page.convert(bit_depth=16)`.

## Vulkan acceleration

When built with the `vulkan` feature, `goresan.gpu` lets you keep frames
resident on a Vulkan 1.1 compute device across multiple filter and analysis
steps. Use `gpu.is_built()` to check whether the installed wheel includes
Vulkan support.

```python
from goresan import deblur, gpu, gray_shades, levels, peaks, posterize

device = gpu.Device()
resident = device.upload(page)
stats = peaks.analyze(resident)
leveled = levels.apply(resident, stats=stats, auto_gamma=True)
sharp = deblur.apply(leveled, method=deblur.Method.EDGE_SHARPEN)
shades = gray_shades.analyze(sharp)
reduced = posterize.apply(sharp, shades=shades, method=posterize.Method.LLOYD_MAX)
output = device.download(reduced)
```

- **Upload & formats**: `device.upload()` accepts Gray, RGB, and planar YUV
  buffers (pass `bit_depth` for `uint16` and omit it for `float32`, which
  reports a frame bit depth of `32`).
- **Device filters & analysis**: `peaks`, `gray_shades`, integer `levels`, and
  both `posterize` methods support 8- to 16-bit device frames; both `deblur`
  methods also support `float32`.
- **Residency & readback**: Filtered frames remain on the device. `peaks`,
  `gray_shades`, and Lloyd–Max fitting read back only histogram counters
  (`peaks.resolve_book` runs on the host).
- **Color detection**: Upload an 8-bit RGB or RGBA buffer (RGBA preserves alpha,
  which the classifiers ignore) and pass the `GpuFrame` to `model.detect()`.
  Vulkan collects tile statistics and the CPU classifiers score them. OGSOX v2
  runs on the CPU only and raises `ValueError` for a `GpuFrame`.

## License

Licensed under the [Mozilla Public License 2.0](https://github.com/noaione/goresan-python/blob/master/LICENSE).
