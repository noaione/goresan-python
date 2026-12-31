# mangacolor — validation and benchmarks

The CPU port of the two `vs-mangacolor` models.

Pack the models using the steps in [MODELS.md](MODELS.md) before benchmarking.
The OGSOV and OGSOX v1 packs unpack to the same bytes as upstream `assets/{ogsov,ogsox}.bin`.

## Parity with the references

`examples/parity.rs` classifies a raw interleaved RGB file:

```sh
cargo run --release -p mangacolor --example parity -- \
  /path/to/models/ogsov-v1.mclrpack page.rgb 1025 777
```

The Python references in `../vs-mangacolor/tests/references/` take the same
pixels in BGR.  On the synthetic fixtures used when the port landed (near-gray,
spot colour, gradient, noise, and a 1025x777 gradient that exercises OGSOX
tiling):

* labels matched on every fixture for both models;
* OGSOV confidence agreed with the reference within float32 accumulation noise
  (≤ 1e-5 absolute);
* OGSOX's signed score agreed with the full ONNX graph on CPU within 1e-2 on
  real pages, with the same labels.  The port sums each tile exactly instead
  of following the graph's `float32` reduction, whose rounding residue is the
  `std` feature on a flat tile and can flip a page on a one-step colour
  change; on such pages it agrees with ONNX Runtime on the GPU instead.

OGSOX v2 fold scores are checked against
ONNX Runtime results recorded by post-processor, within 1e-4, and the gray
checks run against the same pack:

```sh
GORESAN_TEST_MODELS=/path/to/models cargo test -p mangacolor -- --ignored
```

`tools/ogsox_v2_onnx.py` rebuilds the three backbones and the head as ONNX
graphs from `ogsox_v2.npz` and runs them beside the port.  Use it after
changing a kernel:

```sh
uv run --python 3.13 --script crates/mangacolor/tools/ogsox_v2_onnx.py \
  --weights /path/to/ogsox_v2.npz --model /path/to/models/ogsox-v2.mclrpack \
  [page.png ...]
```

It prints the largest difference per page for each backbone, for the head on
the port's own features and for the fold scores end to end, and fails above
`--tolerance` (default 1e-3).  Without pages it generates some.  `--output`
saves the graphs.  They are reconstructions: the weights are the originals but
the node layout is not.  Their fold scores agree with the recorded results of
the original graphs within 1e-6.  Real 2000x1404 pages differ from the port by
up to 2.5e-4 in a feature and 4e-6 in a fold score.

## Benchmarks

```sh
MANGACOLOR_BENCH_MODELS=/path/to/models MANGACOLOR_BENCH_SIZES=1024,2048 \
  cargo bench -p mangacolor --bench detect
```

All three packs run on generated RGB canvases. The benchmark measures the one-pass
de-interleave into reusable planes (NEON structure loads on aarch64) plus the
model's own kernels.  OGSOX v2 reads the interleaved pixels directly.  That is
the cost yosh pays per decoded page.

### Port vs the superseded `ogsov` crate

Apple M4, 2048x2048 synthetic canvases, release profile, criterion means:

| canvas | old `ogsov` (planar input) | this port (RGBA-ready) | speed-up |
| --- | ---: | ---: | ---: |
| solid gray | 1.13 ms | 0.45 ms | 2.5x |
| near gray | 13.85 ms | 8.56 ms | 1.6x |
| color gradient | 13.77 ms | 8.14 ms | 1.7x |
| manga spot colour | 10.74 ms | 6.94 ms | 1.5x |
| color noise | 12.43 ms | 5.01 ms | 2.5x |

The old crate had no SIMD per-pixel kernels and took interleaved RGB directly;
the port adds the NEON/AVX2/AVX-512 mask test, the vectorised dense kernels,
the bounded-histogram order statistics, and a NEON de-interleave (so the new
numbers include work the old ones did not).

OGSOX on the same canvases is 1.6–2.1 ms (512² tiling, five attention heads).

On aarch64 the SIMD kernels use NEON, which is part of the baseline. On x86-64
they are selected at run time: AVX-512 where the CPU has it, otherwise AVX2,
otherwise scalar.  Release wheels need no extra target features. The tables
above were not measured on x86-64.

### OGSOX v2 vs ONNX Runtime

Five real pages, not in the repository, at `eb2c18d` on an Intel i5-11400H: one
thread pinned to one core, AVX2 and FMA, release profile.

| page | size | tiles | before | median | min | IQR | µs/tile | ORT 1T | speed-up | max diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| school_gray_webp | 3168x4320 | 315 | 195.5 ms | 120.8 ms | 113.8 ms | 11.4 ms | 383.5 | 2962.1 ms | 24.5x | 1.31e-6 |
| school_color_webp | 3168x4320 | 315 | 244.5 ms | 165.1 ms | 158.4 ms | 5.4 ms | 524.1 | 2737.5 ms | 16.6x | 6.00e-8 |
| monalisa_unaligned_jpg | 1725x2475 | 108 | 85.4 ms | 55.6 ms | 53.8 ms | 3.6 ms | 514.8 | 999.2 ms | 18.0x | 5.54e-6 |
| dorohedoro_borderline_jpg | 1725x2475 | 108 | 83.7 ms | 59.8 ms | 57.5 ms | 4.4 ms | 553.7 | 979.0 ms | 16.4x | 5.04e-6 |
| tensura_color_jpg | 1600x2278 | 88 | 36.3 ms | 18.8 ms | 18.0 ms | 0.6 ms | 213.6 | 945.7 ms | 50.3x | 1.19e-7 |
| **total** | | 934 | 645.3 ms | **420.2 ms** | 401.4 ms | | 449.9 | 8623.5 ms | 20.5x | 5.54e-6 |

`before` is `ea12df6`.  It and `eb2c18d` ran in alternating, randomised rounds, 24
samples per page.  `max diff` is the largest difference in a fold score.

`ORT 1T` is ONNX Runtime 1.31.1 on the original graphs, the median of three runs
at one tile per batch.  That is its fastest setting here; 32 tiles per batch take
12.1 s.  It times the networks alone, without the tinted gray check, which is why
`school_gray_webp` is gray here although both agree on its score.

The same pages at `8125091` on an Apple M4: one thread, NEON with fused
multiply-add, release profile.

| page | tiles | before | median | min | IQR | µs/tile | ORT 1T | speed-up | max diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| school_gray_webp | 315 | 150.7 ms | 55.4 ms | 54.6 ms | 4.2 ms | 175.9 | 1150.3 ms | 20.8x | 2.09e-6 |
| school_color_webp | 315 | 192.9 ms | 134.2 ms | 132.3 ms | 5.7 ms | 426.2 | 907.5 ms | 6.8x | 5.96e-8 |
| monalisa_unaligned_jpg | 108 | 63.3 ms | 44.4 ms | 42.6 ms | 3.0 ms | 411.1 | 301.5 ms | 6.8x | 5.07e-6 |
| dorohedoro_borderline_jpg | 108 | 69.1 ms | 47.9 ms | 46.4 ms | 1.8 ms | 443.8 | 308.6 ms | 6.4x | 4.60e-6 |
| tensura_color_jpg | 88 | 18.7 ms | 13.8 ms | 13.7 ms | 0.2 ms | 157.0 | 252.8 ms | 18.3x | 5.96e-8 |
| **total** | 934 | 494.6 ms | **295.8 ms** | 289.5 ms | | 316.7 | 2920.7 ms | 9.9x | 5.07e-6 |

Here `before` is `f2bc6e7`, and both ran in alternating rounds, 16 samples per
page.  `ORT 1T` is ONNX Runtime 1.32.0 through ChromaClassifier's own Python
code at one tile per batch, the median of three runs, so it includes cutting the
tiles and the page head.

post-processor has its own engine for the same weights.  At `2b7fca8`, on the
same machine, against `ogsox_v2::score` because it has no gray checks:

| page | post-processor | this port | speed-up |
| --- | ---: | ---: | ---: |
| school_gray_webp | 117.2 ms | 51.2 ms | 2.29x |
| school_color_webp | 194.5 ms | 136.9 ms | 1.42x |
| monalisa_unaligned_jpg | 69.8 ms | 45.0 ms | 1.55x |
| dorohedoro_borderline_jpg | 67.6 ms | 46.1 ms | 1.47x |
| tensura_color_jpg | 25.3 ms | 14.2 ms | 1.79x |
| **total** | 474.5 ms | **293.4 ms** | 1.62x |

Fold scores differ by at most 7.3e-6.  Its engine was built alone, with this
workspace's release profile.

The same pages on the Intel i5-11400H above, one pinned thread, medians of 13
interleaved rounds.  This is `ogsox_v2::detect` against post-processor's
`classify_rgb` at `d9f320c`, which does not run the low chroma check first:

| page | `e68e162` | AVX2 | AVX-512 VNNI | post-processor |
| --- | ---: | ---: | ---: | ---: |
| school_gray_webp | 131.3 ms | 67.1 ms | 65.3 ms | 76.8 ms |
| school_color_webp | 70.5 ms | 30.5 ms | 28.7 ms | 30.1 ms |
| monalisa_unaligned_jpg | 63.1 ms | 39.0 ms | 36.5 ms | 35.8 ms |
| dorohedoro_borderline_jpg | 66.0 ms | 41.5 ms | 37.9 ms | 37.7 ms |
| tensura_color_jpg | 12.4 ms | 6.7 ms | 6.4 ms | 8.6 ms |
| **total** | 343.4 ms | **184.6 ms** | **174.9 ms** | 189.0 ms |

This CPU has no AVX-VNNI, so post-processor runs its residual blocks in
float32.  The AVX2 column is this port with VNNI detection turned off; both
columns give the same scores bit for bit.  Running all three backbones on 256 px
tiles takes 260.1 ms in float32, 250.1 ms quantized with AVX2 and 232.7 ms with
VNNI.  Over these and 160 more pages, quantizing moves the mean fold score by at
most 0.010, and no `detect` verdict differs from `e68e162`.  The last residual
block of `turbo` stays in float32 on x86-64: quantizing it too saves 2% of the
time but moves scores by up to 0.018.

A block that equals the one to its left is not computed again, so flat and smooth
pages gain the most.  Pages of pure noise have no such blocks.

## Tests

```sh
cargo test -p mangacolor
```

The crate's tests cover: the SIMD/scalar differential checks (per-pixel scans,
dense kernels, de-interleave), the histogram-reuse invariants, the ONNX-derived
tile geometry, and the ported reference tests.
