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
model's own kernels.  OGSOX v2 reads the interleaved pixels directly and its
convolutions have no SIMD kernels of their own yet.  That is the cost yosh pays per decoded page.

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

## Tests

```sh
cargo test -p mangacolor
```

The crate's tests cover: the SIMD/scalar differential checks (per-pixel scans,
dense kernels, de-interleave), the histogram-reuse invariants, the ONNX-derived
tile geometry, and the ported reference tests.
