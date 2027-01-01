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

post-processor has its own engine for the same weights.  At `aeddf5c`, on the
same machine, its `classify_rgb` against `ogsox_v2::detect`, which also runs the
low chroma check.  One thread, the median of 30 interleaved runs:

| page | post-processor | this port | speed-up |
| --- | ---: | ---: | ---: |
| school_gray_webp | 84.6 ms | 53.4 ms | 1.59x |
| school_color_webp | 29.2 ms | 21.1 ms | 1.38x |
| monalisa_unaligned_jpg | 44.6 ms | 30.7 ms | 1.45x |
| dorohedoro_borderline_jpg | 45.2 ms | 32.3 ms | 1.40x |
| tensura_color_jpg | 7.5 ms | 4.9 ms | 1.55x |
| **total** | 211.1 ms | **142.3 ms** | 1.48x |

Both were built into one binary with this workspace's release profile.  The
verdicts of both against the exact score, with the same noise and tinted paper
rules:

| pages | count | post-processor wrong | this port wrong |
| --- | ---: | ---: | ---: |
| real pages | 167 | 0 | 0 |
| coloured pages faded towards gray | 60 | 1 | 1 |
| gray pages on generated tinted paper | 312 | 0 | 0 |
| one faint spot on a pattern | 240 | 19 | 0 |

Keeping the last `turbo` block in float32, as on x86-64, moves the mean error of
a quantized page score on the real pages from 0.0027 to 0.0023 and the largest
from 0.020 to 0.016, for 1 to 2% more time.  NEON kernels for the tile
statistics, the `struct_v2` inputs and the exponentials take about 2% off again.

The same pages at `8af2262` on the Intel i5-11400H above: one pinned thread, the
mean of three launches, each the median of 7 interleaved rounds.  This is
`ogsox_v2::detect` against post-processor's `classify_rgb` at `d9f320c`, which
does not run the low chroma check first:

| page | `e68e162` | AVX2 | AVX-512 VNNI | post-processor |
| --- | ---: | ---: | ---: | ---: |
| school_gray_webp | 132.4 ms | 65.6 ms | 63.6 ms | 77.8 ms |
| school_color_webp | 70.0 ms | 28.6 ms | 27.2 ms | 29.9 ms |
| monalisa_unaligned_jpg | 62.5 ms | 37.3 ms | 34.9 ms | 35.6 ms |
| dorohedoro_borderline_jpg | 64.5 ms | 39.7 ms | 36.2 ms | 38.0 ms |
| tensura_color_jpg | 12.6 ms | 6.4 ms | 6.2 ms | 8.5 ms |
| **total** | 341.9 ms | **177.6 ms** | **168.0 ms** | 189.8 ms |

This CPU has no AVX-VNNI, so post-processor runs its residual blocks in
float32.  The AVX2 column is this port with VNNI detection turned off; both
columns give the same scores bit for bit.  Running all three backbones on 256 px
tiles takes 247.0 ms in float32, 244.4 ms quantized with AVX2 and 227.1 ms with
VNNI.  Over these and 160 more pages, quantizing moves the mean fold score by at
most 0.010, and no `detect` verdict differs from `e68e162`.

The shortcuts of `detect` can still change a verdict when colour is very faint.
Against the exact score, with the same noise and tinted paper rules:

| generated pages | pages | wrong before | wrong at `80c887b` |
| --- | ---: | ---: | ---: |
| coloured pages faded towards gray, and their full versions | 2541 | 34 | 16 |
| one faint spot on a pattern | 720 | 70 | 18 |

Both sets were used to choose the limits.  27 of the 34 that remain are faint
colour that passes as tinted paper, where a recheck would double the time of
pages like `school_gray_webp`.  The five pages above take as long as before, and
so do 160 others within the noise (+1.1%).  The full versions of the first set
take 9% longer.

### OGSOX v2 on x86-64, step by step

The total of the same five pages after each change, with VNNI, from the same
rounds as the table above.  Launches differ by 1 to 2%, so the smaller steps only
mean something together:

| commit | change | total |
| --- | --- | ---: |
| `e68e162` | residual blocks widened to `i16` with AVX2 | 341.9 ms |
| `0b2565a` | INT8 residual blocks and `i16` projections, with VNNI if present | 249.8 ms |
| `a64fdae` | recheck borderline scores in float32 | 247.5 ms |
| `435e843` | check reused `turbo` repeats against the other stems | 250.7 ms |
| `90cae3a` | no float stems in the `turbo` pass | 233.8 ms |
| `05e5433` | find the depthwise range and pool rows with AVX2 | 218.0 ms |
| `9fe0205` | scan tiles with AVX2 | 175.9 ms |
| `b5d58dd` | fix which `avx8` rows two tiles share | 176.2 ms |
| `ba719f5` | tile statistics and high pass with AVX2 | 170.7 ms |
| `7ee9894` | no stems for solid tiles | 171.4 ms |
| `e6ebded` | last `turbo` block back in float32, for accuracy | 174.4 ms |
| `2a4de00` | chroma of a tile from its statistics | 173.8 ms |
| `cf771b4` | `struct_v2` inputs with AVX2 | 173.1 ms |
| `bffc11d` | mean of the largest values with AVX2 | 171.2 ms |
| `c1dca79` | SiLU and head exponentials with AVX2 | 169.1 ms |
| `8af2262` | working buffers on 32-byte boundaries | 168.0 ms |

`e6ebded` is slower on purpose: quantizing that block too moves scores by up to
0.018 instead of 0.010.

These were measured on the same CPU and left out:

| idea | result |
| --- | --- |
| Q2.13 pixel stem, as on aarch64 | 11% slower per textured block than float32 with fused multiply-add |
| fixed-point `struct_v2` inputs | preparing them costs more than the convolution saves |
| scaling channels to equal ranges before INT8 | score differences up to 17 times larger |
| full-range INT8 weights, VNNI only | the largest score difference doubles |
| aligned weights | no gain |

A block that equals the one to its left is not computed again, so flat and smooth
pages gain the most.  Pages of pure noise have no such blocks.

## Tests

```sh
cargo test -p mangacolor
```

The crate's tests cover: the SIMD/scalar differential checks (per-pixel scans,
dense kernels, de-interleave), the histogram-reuse invariants, the ONNX-derived
tile geometry, and the ported reference tests.
