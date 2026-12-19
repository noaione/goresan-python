# agents

## project

`goresan` is the manga page toolkit for Python: spread detection, color
detection, peaks, gray shades, levels, posterize and deblur, on the CPU and
optionally on Vulkan. it works on decoded pixels; file handling belongs to the
caller.

- `crates/goresan`: the pyo3 module, built as `goresan._goresan`. python sources
  and stubs in `src-maturin/goresan`, tests in `tests/`.
- `crates/goresan-vulkan`: the Vulkan runtime, behind the `vulkan` feature.
- `crates/mangaspreads`: spread detection.
- `crates/mangacolor`: the OGSOV and OGSOX classifiers. `MODELS.md` describes the
  `.mclrpack` files, which are never shipped in wheels.
- `crates/unsize`: resolution detection
- `crates/mangafilters`: the filter algorithms, vendored from `vs-nimages`
  (`crates/nimages` at 3072f84).
- references: `../mangaspreads` for the original spread API and tests,
  `../vs-nimages` for filter behaviour and golden fixtures, `../vs-mangacolor`
  for Vulkan color features.

python 3.12 or newer, stable-ABI (`abi3-py312`), `abi3t-py315` and a
version-specific 3.14t build.

## rules

- **commit as you go, never push.** one topic per commit.
- **no conventional commits.** the subject is `stuff: changed thing` or
  `stuff/specific: changed thing`, lowercase words. no body unless the change
  needs an explanation.
- **no co-author.** no session links or other trailers either.
- **format with the project tools.** `cargo fmt --all`, `cargo clippy
  --all-targets -- -D warnings`, `ruff check`, `ruff format` and `pyrefly`,
  installed into `.venv` at the repository root.
- **keep the layers.** `mangaspreads`, `mangacolor` and `mangafilters` stay
  usable from Rust alone. buffer handling, exception mapping and stubs live in the
  binding crate.
- **no `image` crate** anywhere in the workspace.
- **errors** use the workspace `thiserror`. keep public variants and messages;
  map `mangafilters` errors at the binding boundary.
- **licences.** this project is MPL-2.0.

## testing

set `PYO3_PYTHON` to a supported interpreter.

```console
cargo test --locked --workspace
cd crates/goresan && ../../.venv/bin/maturin develop --features vulkan && ../../.venv/bin/python -m pytest -q
```

- `tests/test_gambaran.py` is skipped unless `gambaran` imports; CI does not
  install it.
- `tests/test_vulkan.py` needs a Vulkan device.
- benchmarks: `cargo bench --locked -p mangaspreads --bench detect`, and for
  color see `crates/mangacolor/BENCHMARKS.md` (generated inputs only). run
  Criterion on native x86-64 before a release.

## docs and releasing

- `README.md` is for users.
- update `CHANGELOG.md` for anything a user can see. internal refactors and
  benchmarks stay in the commit history. 0.0.1 was released as `genga-panel`.
- a tag `vX.Y.Z` must match the workspace version and have a `## [X.Y.Z]`
  changelog section.

## pitfalls

- copy python buffers into owned storage before detaching.
- SIMD is chosen at run time on x86-64, with NEON on aarch64 and a scalar
  fallback. never force target features in cargo config.
- the float32 reduction order decides results: keep the seam reducer's lanes and
  tails. no fused multiply-add. OGSOX's tile sums are exact integers
  (`CHROMA_UNIT`), so their order is free; keep them exact.
- keep Pillow's resize pass order and rounding and the mirrored Gaussian blur in
  spread detection, and the little-endian float32 edge bands.
- the spread fixtures come from `../mangaspreads/tests/reference` with its
  gray and paper luma patched to BT.709. regenerate them with that patch, or
  colour pages go back to BT.601.
- `spreads.load_features` must keep reading `mangaspreads` and `genga-panel`
  pickles. keep `pulp` out of the dependency tree.
- integer samples stay in their native units. `uint16` buffers need an explicit
  `bit_depth`.
- `levels` and `posterize` map every plane of a YUV tuple; `deblur` keeps chroma.
- a `gambaran.Image` is different (`src/gambaran.rs`, no build or install
  dependency): only luma or Lab lightness changes, `levels` and `posterize` edit
  palettes, and other modes are converted by gambaran.
- Vulkan frames stay on the device; only histogram counters are read back. keep
  the upstream GPU format limits and CPU/GPU parity.
- the user edits files while you work. re-read before editing and never revert
  their changes.
- the sandbox may block uv's default cache. set `UV_CACHE_DIR` inside the
  workspace when a command fails on cache permissions.
- writing style: lowercase headings, direct sentences, comments explain why.
