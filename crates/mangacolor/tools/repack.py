#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx>=1.17"]
# ///
"""Repack OGSOV and OGSOX source weights into portable runtime model files."""

from __future__ import annotations

import argparse
import lzma
import struct
import zipfile
import zlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import onnx  # pyrefly: ignore[missing-import]
from google.protobuf.message import DecodeError
from onnx import numpy_helper  # pyrefly: ignore[missing-import]

LOOKUP_SHAPE = (256, 256, 256)
CONTAINER_MAGIC = b"MCLR"
CONTAINER_VERSION = 1
XZ_FILTER = {"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "dict_size": 8 << 20}
OGSOV_LAYERS = ((0, 512, 32), (3, 512, 512), (6, 1, 512))
OGSOX_SHAPES = {
    "W1": (256, 9),
    "b1": (256,),
    "ln1g": (128,),
    "ln1b": (128,),
    "W2": (16, 128),
    "b2": (16,),
    "ln2g": (16,),
    "ln2b": (16,),
    "Wa1": (16, 64),
    "ba1": (64,),
    "Wa2": (64,),
    "Wc1": (64, 16),
    "bc1": (64,),
    "Wc2": (2, 64),
    "bc2": (2,),
}


def residual_shapes(channels: int) -> list[tuple[int, ...]]:
    """Scale, depthwise 3x3 and pointwise 1x1 convolution."""
    return [(1, channels, 1, 1), (channels, 1, 3, 3), (channels,), (channels, channels, 1, 1), (channels,)]


# Shapes of `t0`, `t1`, ... in each source ONNX graph or NPZ.
OGSOX_V2_SHAPES = {
    "avx8": [
        *((8, 3, 1, 1), (8,)),
        *residual_shapes(16),
        *residual_shapes(16),
        *((112,), (112,), (128, 112), (128,), (32, 128), (32,), (32,), (32,), (1, 32), (1,)),
    ],
    "turbo": [
        *((24, 22, 1, 1), (24,)),
        *residual_shapes(24),
        *residual_shapes(24),
        *residual_shapes(24),
        *((16, 12), (16,), (16,), (16,), (264,), (264,), (64, 280), (64,), (64,), (64,), (1, 64), (1,)),
    ],
    "struct": [
        *((8, 3, 1, 1), (8,)),
        *((16, 49, 1, 1), (16,), *residual_shapes(16)),
        *((24, 16, 1, 1), (24,), *residual_shapes(24)),
        *((32, 24, 1, 1), (32,), *residual_shapes(32)),
        *((48, 32, 1, 1), (48,), *residual_shapes(48)),
        *((108,), (108,), (64, 108), (64,), (96, 64), (96,)),
        *((252,), (252,), (128, 252), (128,), (32, 128), (32,), (32,), (32,), (1, 32), (1,)),
    ],
    "head": [(1, 1, 131), (1, 1, 131), (1, 393), (1,)] * 5,
}


def read_mask(source: Path) -> np.ndarray:
    with np.load(source, allow_pickle=False) as arrays:
        mask = arrays["mask_lookup"]
    if mask.shape != LOOKUP_SHAPE or mask.dtype.kind not in "biu" or mask.itemsize != 1:
        raise ValueError(f"{source}: mask_lookup must have shape {LOOKUP_SHAPE} and bool, int8 or uint8 dtype")
    return np.ascontiguousarray(mask, dtype=bool)


def encode_lookup(mask: np.ndarray) -> tuple[int, bytes]:
    flat = mask.ravel()
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    # An extra zero boundary starts the stream with a false run when needed.
    start = [0, 0] if flat[0] else [0]
    runs = np.diff(np.concatenate((start, edges, [flat.size]))).astype("<u4")

    channels = np.arange(256)
    gr_max = np.maximum.outer(channels, channels)
    gr_min = np.minimum.outer(channels, channels)
    min_spread = 256
    for blue, selected in enumerate(mask):
        if selected.any():
            spread = np.maximum(gr_max, blue) - np.minimum(gr_min, blue)
            min_spread = min(min_spread, int(spread[selected].min()))
    return min_spread, struct.pack("<I", runs.size) + runs.tobytes()


def read_tensor(array: np.ndarray, shape: tuple[int, ...], label: str, *, item_sizes: tuple[int, ...]) -> np.ndarray:
    if array.shape != shape or array.dtype.kind != "f" or array.itemsize not in item_sizes:
        raise ValueError(f"{label}: expected shape {shape} and float dtype, got {array.shape} {array.dtype}")
    with np.errstate(over="ignore"):
        values = np.ascontiguousarray(array, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError(f"{label}: parameters must be finite in float32")
    if array.itemsize > values.itemsize and not np.array_equal(array, values):
        raise ValueError(f"{label}: parameters cannot be represented exactly in float32")
    return values


def read_ogsov(source: Path) -> list[np.ndarray]:
    tensors = []
    with np.load(source, allow_pickle=False) as arrays:
        for classifier in range(5):
            for layer, rows, columns in OGSOV_LAYERS:
                for suffix, shape in (("weight", (rows, columns)), ("bias", (rows,))):
                    name = f"{classifier}.{layer}.{suffix}"
                    tensors.append(read_tensor(arrays[name], shape, f"{source}: {name}", item_sizes=(4, 8)))
    return tensors


def read_ogsox(source: Path) -> list[np.ndarray]:
    graph = onnx.load(source, load_external_data=False).graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    tensors = []
    for head, value in enumerate((93, 128, 162, 196, 230)):
        for index, (name, shape) in enumerate(OGSOX_SHAPES.items()):
            initializer = {
                "Wa1": f"val_{value}",
                "Wa2": f"val_{value + 2}",
            }.get(name, f"lifted_tensor_{1 + 15 * head + index}")
            tensor = initializers[initializer]
            label = f"{source}: head {head} {name} ({initializer})"
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                raise ValueError(f"{label}: expected inline data")
            source_shape = (*shape, 1) if name == "Wa2" else shape
            values = read_tensor(numpy_helper.to_array(tensor), source_shape, label, item_sizes=(4,))
            # Wa1 is stored input-major. Wa2's only column is the stored vector.
            tensors.append(values)
    return tensors


OGSOX_V2_ONNX = {
    "avx8": "avx8_lin1x1_b32.onnx",
    "turbo": "turbo1ms_student.onnx",
    "struct": "struct_v2_student_b32.onnx",
    "head": "head_bg_contrast_lse_5folds.onnx",
}


def read_ogsox_v2_onnx(source: Path) -> list[np.ndarray]:
    """Read OGSOX v2 parameters straight from the four ChromaClassifier ONNX graphs."""
    tensors: list[np.ndarray] = []
    for graph_name, expected_shapes in OGSOX_V2_SHAPES.items():
        path = source / OGSOX_V2_ONNX[graph_name]
        graph = onnx.load(path, load_external_data=False).graph
        initializers = {tensor.name: tensor for tensor in graph.initializer}
        for index, shape in enumerate(expected_shapes):
            name = f"t{index}"
            tensor = initializers[name]
            label = f"{path}: {name}"
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                raise ValueError(f"{label}: expected inline data")
            tensors.append(read_tensor(numpy_helper.to_array(tensor), shape, label, item_sizes=(4,)))

        if graph_name == "head":
            constants = {
                node.output[0]: numpy_helper.to_array(attr.t)
                for node in graph.node
                if node.op_type == "Constant"
                for attr in node.attribute
                if attr.name == "value"
            }
            producers = {out: node for node in graph.node for out in node.output}

            cal_a: list[float] = []
            cal_b: list[float] = []
            tanh_nodes = [node for node in graph.node if node.op_type == "Tanh"]
            if len(tanh_nodes) != 5:
                raise ValueError(f"{path}: expected 5 fold Tanh nodes, got {len(tanh_nodes)}")
            for fold, tanh in enumerate(tanh_nodes):
                # Each fold ends with Mul(raw, cal_a) -> Add(..., cal_b) -> Div(..., 3.0) -> Tanh.
                div = producers[tanh.input[0]]
                if (
                    div.op_type != "Div"
                    or abs(_scalar_const(constants, div.input[1], path, f"fold {fold} div") - 3.0) > 1e-6
                ):
                    raise ValueError(f"{path}: unexpected Div(3.0) before Tanh in fold {fold}")
                add = producers[div.input[0]]
                if add.op_type != "Add":
                    raise ValueError(f"{path}: unexpected Add before Div in fold {fold}")
                mul = producers[add.input[0]]
                if mul.op_type != "Mul":
                    raise ValueError(f"{path}: unexpected Mul before Add in fold {fold}")
                cal_a.append(_scalar_const(constants, mul.input[1], path, f"fold {fold} cal_a"))
                cal_b.append(_scalar_const(constants, add.input[1], path, f"fold {fold} cal_b"))
            tensors.append(read_tensor(np.asarray(cal_a, dtype="<f4"), (5,), f"{path}: cal_a", item_sizes=(4,)))
            tensors.append(read_tensor(np.asarray(cal_b, dtype="<f4"), (5,), f"{path}: cal_b", item_sizes=(4,)))
    return tensors


def _scalar_const(constants: dict[str, np.ndarray], name: str, path: Path, label: str) -> float:
    value = np.asarray(constants[name], dtype=np.float32)
    if value.size != 1:
        raise ValueError(f"{path}: expected scalar constant for {label}, got {value.shape}")
    return float(value.reshape(-1)[0])


def read_ogsox_v2(source: Path) -> list[np.ndarray]:
    if source.is_dir():
        return read_ogsox_v2_onnx(source)
    shapes = {
        f"{graph}.t{index}": shape for graph, group in OGSOX_V2_SHAPES.items() for index, shape in enumerate(group)
    }
    shapes |= {"head.cal_a": (5,), "head.cal_b": (5,)}
    with np.load(source, allow_pickle=False) as arrays:
        return [
            read_tensor(arrays[name], shape, f"{source}: {name}", item_sizes=(4,)) for name, shape in shapes.items()
        ]


def pack_model(
    family: str,
    magic: bytes,
    format_version: int,
    tensors: list[np.ndarray],
    mask: np.ndarray | None,
    *,
    revision: int,
) -> tuple[str, bytes]:
    min_spread, lookup = (256, b"") if mask is None else encode_lookup(mask)
    parameters = b"".join(values.tobytes(order="C") for values in tensors)
    planes = np.frombuffer(parameters, dtype=np.uint8).reshape(-1, 4).T.copy()
    # Move each exponent to its own byte without changing any float32 bits.
    fraction_sign = (planes[2] & 0x7F) | (planes[3] & 0x80)
    planes[3] = (planes[3] << 1) | (planes[2] >> 7)
    planes[2] = fraction_sign
    reordered = planes.tobytes() + lookup
    payload = min(
        (lzma.compress(reordered, check=lzma.CHECK_CRC32, filters=[{**XZ_FILTER, "lc": lc}]) for lc in (0, 3)),
        key=len,
    )
    if len(payload) < len(parameters) + len(lookup):
        format_version += 1
    else:
        payload = parameters + lookup
    header = struct.pack("<4sI4sII", CONTAINER_MAGIC, CONTAINER_VERSION, magic, format_version, min_spread)
    return f"{family}-v{revision}.mclrpack", header + payload


def write_pack(path: Path, packed: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
        temporary.write(packed)
        # Close the handle before replacing the destination on Windows.
        temporary.close()
        Path(temporary.name).replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, required=True, help="directory containing the source NPZ and ONNX files"
    )
    parser.add_argument("--output", type=Path, required=True, help="root of the packed model directory")
    parser.add_argument("--model", choices=("all", "ogsov", "ogsox", "ogsox-v2"), default="all")
    args = parser.parse_args()

    ogsov = args.weights / "ogsov_weights.npz"
    if not ogsov.is_file():
        ogsov = args.weights / "ogsov.npz"
    ogsox = args.weights / "ogsox_classifier_optimized.onnx"
    lookup = args.weights / "ogsox_lookup_table.npz"
    ogsox_v2: Path | None = None
    if (args.weights / OGSOX_V2_ONNX["avx8"]).is_file():
        ogsox_v2 = args.weights
    elif (args.weights / "ChromaClassifier" / OGSOX_V2_ONNX["avx8"]).is_file():
        ogsox_v2 = args.weights / "ChromaClassifier"
    elif (args.weights / "ogsox_v2.npz").is_file():
        ogsox_v2 = args.weights / "ogsox_v2.npz"
    packages = []
    try:
        ogsov_mask = read_mask(ogsov) if args.model in ("all", "ogsov") else None
        if ogsov_mask is not None:
            packages.append(pack_model("ogsov", b"OGSV", 1, read_ogsov(ogsov), ogsov_mask, revision=1))
        if args.model in ("all", "ogsox"):
            lookup_source = lookup if lookup.is_file() else ogsov
            ogsox_mask = ogsov_mask if lookup_source == ogsov and ogsov_mask is not None else read_mask(lookup_source)
            if ogsov_mask is not None and not np.array_equal(ogsov_mask, ogsox_mask):
                raise ValueError(f"{ogsov} and {lookup} have different mask_lookup tables")
            packages.append(pack_model("ogsox", b"OGSX", 2, read_ogsox(ogsox), ogsox_mask, revision=1))
        if args.model == "ogsox-v2" or (args.model == "all" and ogsox_v2 is not None):
            if ogsox_v2 is None:
                raise FileNotFoundError(
                    f"no ChromaClassifier ONNX directory or ogsox_v2.npz found under {args.weights}"
                )
            packages.append(pack_model("ogsox", b"OGX2", 1, read_ogsox_v2(ogsox_v2), None, revision=2))

        args.output.mkdir(parents=True, exist_ok=True)
        for name, packed in packages:
            path = args.output / name
            write_pack(path, packed)
            print(f"{path} ({len(packed)} bytes)")
    except (OSError, KeyError, ValueError, DecodeError, lzma.LZMAError, zipfile.BadZipFile, zlib.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
