# Mangacolor model packs

Each `.mclrpack` holds one model. The current packs are `ogsov-v1.mclrpack`,
`ogsox-v1.mclrpack` and `ogsox-v2.mclrpack`. Load a file explicitly through
the same entry point. The header identifies the model even if you rename the
file.

```python
from goresan import color

model = color.load_model("ogsox-v1.mclrpack")
prediction = model.detect(decoded_rgb)
```

Keep the loaded model to classify more pages. `model.family` is `OGSOV` or
`OGSOX` and `model.revision` identifies its revision. `detect()` returns an
`OgsovPrediction`, `OgsoxPrediction` or `OgsoxV2Prediction` accordingly. Rust
callers use `mangacolor::Model::from_file()` and match the `Prediction` enum
returned by `Model::detect()`.

## Repack source weights

```sh
uv run --python 3.13 --script crates/mangacolor/tools/repack.py \
  --weights /path/to/source-weights --output /path/to/models
```

The input directory contains `ogsov_weights.npz` (or `ogsov.npz`) and
`ogsox_classifier_optimized.onnx`. OGSOX uses `ogsox_lookup_table.npz` when
present and otherwise takes the lookup from the OGSOV NPZ. When packing both
models with a separate OGSOX lookup, the script verifies that both sources
agree. Use `--model ogsov`, `--model ogsox` or `--model ogsox-v2` to pack an
individual model.

OGSOX v2 is read directly from the four `ChromaClassifier` ONNX graphs
(`avx8_lin1x1_b32.onnx`, `turbo1ms_student.onnx`, `struct_v2_student_b32.onnx`,
`head_bg_contrast_lse_5folds.onnx`) when `--weights` points at that directory
or contains a `ChromaClassifier/` subdirectory, or from `ogsox_v2.npz`
otherwise. The default `--model all` includes it when present.

## File layout

Integers and floats use little-endian byte order. The 8-byte container
header precedes the 12-byte model header. Together they use `<4sI4sII`.

| Offset | Field | Value |
| --- | --- | --- |
| 0 | Container magic | `MCLR` |
| 4 | Container version | `1` |
| 8 | Model magic | `OGSV` for OGSOV, `OGSX` for OGSOX, `OGX2` for OGSOX v2 |
| 12 | Model layout version | `OGSV` v1 or v2, `OGSX` v2 or v3, `OGX2` v1 or v2 |
| 16 | Minimum channel spread | Smallest spread among lookup hits, or `256` for an empty or absent lookup |
| 20 | Body | Parameters followed by the lookup, encoded as described below |

The container version controls framing. The model magic and layout version
determine the parameter order, shapes and body encoding. `OGSV` and `OGSX`
describe the first revision of their models, `OGX2` the second revision of
OGSOX.

### Parameter order

All weights are float32 in C order. OGSOV stores five classifiers. Each
classifier stores the following shapes in order.

| Tensor | Shape |
| --- | --- |
| `w1`, `b1` | `(512, 32)`, `(512,)` |
| `w2`, `b2` | `(512, 512)`, `(512,)` |
| `w3`, `b3` | `(1, 512)`, `(1,)` |

OGSOX stores five heads extracted from the source ONNX initializers. Each
head has these tensors in order. `Wa1` is input-major and `Wa2` stores the
only column of its original `(64, 1)` tensor.

| Tensor | Shape |
| --- | --- |
| `W1`, `b1`, `ln1g`, `ln1b` | `(256, 9)`, `(256,)`, `(128,)`, `(128,)` |
| `W2`, `b2`, `ln2g`, `ln2b` | `(16, 128)`, `(16,)`, `(16,)`, `(16,)` |
| `Wa1`, `ba1`, `Wa2` | `(16, 64)`, `(64,)`, `(64,)` |
| `Wc1`, `bc1`, `Wc2`, `bc2` | `(64, 16)`, `(64,)`, `(2, 64)`, `(2,)` |

OGSOX v2 stores 104,989 parameters in the order of its source NPZ: `avx8.t0` to
`avx8.t21`, `turbo.t0` to `turbo.t28`, `struct.t0` to `struct.t45`, `head.t0` to
`head.t19`, `head.cal_a` and `head.cal_b`. Convolutions keep their ONNX
`(out, in, height, width)` order. `OGSOX_V2_SHAPES` in `tools/repack.py` lists
every shape.

### Body encoding

`OGSV` v1, `OGSX` v2 and `OGX2` v1 store the parameter bytes directly. `OGSV`
v2, `OGSX` v3 and `OGX2` v2 store the body in one XZ stream. The first bytes of the decompressed
stream are four consecutive byte planes. Each plane has one byte per
parameter, in parameter order. For each IEEE 754 float32 word, the planes
contain fraction bits 0–7, fraction bits 8–15, fraction bits 16–22 with the
sign in bit 7, and the eight exponent bits, respectively. This permutation
preserves all 32 bits. The repacker emits the raw layout if XZ would be larger.

OGSOX v2 has no lookup, so its body ends with the parameters. For the other
models the lookup follows them in both encodings. A `u32` run count is
followed by that many `u32` lengths. Runs alternate false and true, starting
with false. They cover exactly `256³` entries in C order with blue, green and
red axes. The first length can be zero if the table starts true.
