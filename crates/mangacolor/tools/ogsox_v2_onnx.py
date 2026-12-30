# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx>=1.17", "onnxruntime>=1.20", "pillow>=11"]
# ///
"""Rebuild the OGSOX v2 graphs from their weights and compare the Rust port with ONNX Runtime.

The graphs are reconstructed from the port, not copied from the source models: the weights
are the originals, but node names and layout are not. They use stock ONNX operators over
whole tiles, so they share no kernel, stem reuse or solid-tile shortcut with the port.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx  # pyrefly: ignore[missing-import]
import onnxruntime  # pyrefly: ignore[missing-import]
from onnx import TensorProto, helper, numpy_helper  # pyrefly: ignore[missing-import]
from PIL import Image

MANIFEST = Path(__file__).resolve().parents[1] / "Cargo.toml"
PORT = ["cargo", "run", "-q", "--release", "--manifest-path", MANIFEST, "--example", "ogsox_v2_features", "--"]
TILE, STRIDE, BATCH = 256, 208, 8
# Columns of the feature vector the head reads.
BACKBONES = {"struct": slice(0, 33), "turbo": slice(33, 98), "avx8": slice(98, 131)}
type Value = str | float | np.ndarray


class Graph:
    """Appends nodes in order; arrays and numbers become initializers."""

    def __init__(self, name: str, weights: dict[str, np.ndarray]) -> None:
        self.name = name
        self.weights = weights
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []
        self.next_weight = 0

    def constant(self, value: Value | list[int]) -> str:
        if isinstance(value, str):
            return value
        array = np.asarray(value, dtype=np.int64 if isinstance(value, list) else np.float32)
        name = f"c{len(self.initializers)}"
        self.initializers.append(numpy_helper.from_array(array, name))
        return name

    def op(self, kind: str, *inputs: Value | list[int], **attributes: object) -> str:
        name = f"n{len(self.nodes)}"
        # TopK is the only operator here with a second output.
        outputs = [name, f"{name}_indices"] if kind == "TopK" else [name]
        self.nodes.append(helper.make_node(kind, [self.constant(value) for value in inputs], outputs, **attributes))
        return name

    def take(self, count: int = 1) -> list[np.ndarray]:
        """The next weights, which the source numbers in the order the graph uses them."""
        first = self.next_weight
        self.next_weight += count
        return [self.weights[f"{self.name}.t{index}"] for index in range(first, self.next_weight)]

    def model(self, elem_type: int, shape: list[str | int], result: str) -> onnx.ModelProto:
        if f"{self.name}.t{self.next_weight}" in self.weights:
            raise ValueError(f"{self.name}: weights left over after t{self.next_weight - 1}")
        self.nodes.append(helper.make_node("Identity", [result], ["output"]))
        graph = helper.make_graph(
            self.nodes,
            self.name,
            [helper.make_tensor_value_info("input", elem_type, shape)],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["rows", "values"])],
            self.initializers,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(model)
        return model

    # --- layers ---

    def concat(self, *values: str) -> str:
        return self.op("Concat", *values, axis=1)

    def pool(self, kind: str, value: str, size: int) -> str:
        return self.op(kind, value, kernel_shape=[size, size], strides=[size, size])

    def mean(self, value: str) -> str:
        return self.op("ReduceMean", value, axes=[2, 3], keepdims=1)

    def std(self, value: str, epsilon: float = 0.0) -> str:
        centered = self.op("Sub", value, self.mean(value))
        return self.op("Sqrt", self.op("Add", self.mean(self.op("Mul", centered, centered)), epsilon))

    def flat(self, *values: str) -> str:
        """Join `(N, C, 1, 1)` statistics into `(N, features)`."""
        return self.op("Flatten", self.concat(*values), axis=1)

    def max_mean(self, value: str) -> list[str]:
        return [self.op("ReduceMax", value, axes=[2, 3], keepdims=1), self.mean(value)]

    def top_mean(self, value: str, k: int) -> str:
        cells = self.op("Reshape", value, [0, 0, -1])
        top = self.op("TopK", cells, [k], axis=2)
        return self.op("Unsqueeze", self.op("ReduceMean", top, axes=[2], keepdims=1), [3])

    def soft_clamp(self, value: str, limit: float) -> str:
        return self.op("Div", self.op("Mul", value, limit), self.op("Add", self.op("Abs", value), limit))

    def silu(self, value: str) -> str:
        return self.op("Mul", value, self.op("Sigmoid", value))

    def norm(self, value: str) -> str:
        return self.op("LayerNormalization", value, *self.take(2), axis=-1, epsilon=1e-5)

    def linear(self, value: str) -> str:
        return self.op("Gemm", value, *self.take(2), transB=1)

    def conv_relu(self, value: str) -> str:
        return self.op("Relu", self.op("Conv", value, *self.take(2)))

    def residual(self, value: str) -> str:
        scale, depthwise, bias = self.take(3)
        padded = self.op("Pad", value, [0, 0, 1, 1, 0, 0, 1, 1], mode="reflect")
        hidden = self.conv_relu(self.op("Conv", padded, depthwise, bias, group=len(bias)))
        return self.op("Add", value, self.op("Mul", hidden, scale))

    def projection(self, features: str) -> str:
        """The embedding and logit that end `avx8` and `struct`."""
        hidden = self.silu(self.linear(self.norm(features)))
        embedding = self.soft_clamp(self.norm(self.linear(hidden)), 5.0)
        return self.concat(embedding, self.soft_clamp(self.linear(embedding), 5.0))

    # --- inputs ---

    def pixels(self) -> str:
        rgb = self.op("Transpose", self.op("Cast", "input", to=TensorProto.FLOAT), perm=[0, 3, 1, 2])
        return self.op("Div", rgb, 255.0)

    def differences(self, rgb: str) -> str:
        """`(r - g, g - b, r - b)`."""
        kernel = np.array([[1, -1, 0], [0, 1, -1], [1, 0, -1]], dtype=np.float32)
        return self.op("Conv", rgb, kernel.reshape(3, 3, 1, 1))

    def negative_max(self, value: str, size: int) -> str:
        """`-min` over each cell."""
        return self.pool("MaxPool", self.op("Neg", value), size)

    def difference_range(self, d: str) -> list[str]:
        """Maximum, minimum, their sum and their distance per 4x4 cell."""
        high, low = self.pool("MaxPool", d, 4), self.op("Neg", self.negative_max(d, 4))
        return [high, low, self.op("Add", high, low), self.op("Sub", high, low)]


def build_avx8(weights: dict[str, np.ndarray]) -> onnx.ModelProto:
    g = Graph("avx8", weights)
    rgb = g.pixels()
    stem = g.take(2)
    response = g.op("Abs", g.op("Conv", rgb, *stem))
    average = g.op("Conv", g.pool("AveragePool", rgb, 4), *stem)
    fine = g.residual(g.residual(g.concat(g.pool("MaxPool", response, 4), average)))
    middle = g.pool("AveragePool", fine, 4)
    coarse = g.pool("AveragePool", middle, 4)
    features = g.flat(*g.max_mean(fine), *g.max_mean(middle), *g.max_mean(coarse), g.mean(average), g.mean(response))
    return g.model(TensorProto.UINT8, ["tiles", TILE, TILE, 3], g.projection(features))


def build_turbo(weights: dict[str, np.ndarray]) -> onnx.ModelProto:
    g = Graph("turbo", weights)
    rgb = g.pixels()
    average = g.pool("AveragePool", rgb, 4)
    d = g.differences(average)
    green = g.op("Slice", rgb, [1], [2], [1])
    green_range = g.op("Add", g.pool("MaxPool", green, 4), g.negative_max(green, 4))
    centered = g.op("Sub", d, g.mean(d))
    fine = g.conv_relu(g.concat(average, d, *g.difference_range(g.differences(rgb)), centered, green_range))
    for _ in range(3):
        fine = g.residual(fine)
    middle = g.pool("AveragePool", fine, 4)
    coarse = g.pool("AveragePool", middle, 4)

    page = g.flat(g.mean(average), g.std(average), g.mean(d), g.std(d))
    page = g.norm(g.op("Relu", g.linear(page)))
    statistics = [*g.max_mean(fine), g.std(fine)]
    for value, k in ((middle, 8), (coarse, 4)):
        high, mean = g.max_mean(value)
        statistics += [high, g.top_mean(value, k), mean, g.std(value)]
    spatial = g.norm(g.flat(*statistics))
    embedding = g.norm(g.silu(g.linear(g.concat(spatial, page))))
    return g.model(TensorProto.UINT8, ["tiles", TILE, TILE, 3], g.concat(embedding, g.linear(embedding)))


def build_struct(weights: dict[str, np.ndarray]) -> onnx.ModelProto:
    g = Graph("struct", weights)
    rgb = g.pixels()
    stem = g.take(2)
    average = g.pool("AveragePool", rgb, 4)
    d = g.differences(average)
    pixel_d = g.differences(rgb)
    extremes = g.difference_range(pixel_d)
    quarters = g.op("Sub", g.pool("MaxPool", pixel_d, 2), g.negative_max(pixel_d, 2))
    luma = g.op("Conv", average, np.array([0.299, 0.587, 0.114], dtype=np.float32).reshape(1, 3, 1, 1))
    around = g.op("AveragePool", d, kernel_shape=[3, 3], pads=[1, 1, 1, 1], count_include_pad=0)
    high_pass = g.op("Abs", g.op("Sub", d, around))
    contrast = g.op("Div", d, g.op("Add", g.mean(high_pass), 0.008))
    channels = g.concat(
        d,
        *extremes,
        g.pool("MaxPool", g.op("Abs", quarters), 2),
        g.op("Mul", d, luma),
        g.op("Mul", d, g.op("Sub", 1.0, luma)),
        high_pass,
        g.soft_clamp(contrast, 15.0),
        g.op("Sub", d, g.mean(d)),
        g.pool("MaxPool", g.op("Abs", g.op("Conv", rgb, *stem)), 4),
        g.op("Conv", average, *stem),
    )
    stages = [g.residual(g.conv_relu(channels))]
    for _ in range(3):
        stages.append(g.residual(g.conv_relu(g.pool("AveragePool", stages[-1], 2))))

    page = [g.mean(d), g.std(d, 1e-8), g.mean(high_pass), g.mean(extremes[3])]
    last = g.max_mean(stages[3])
    film = g.op("Tanh", g.linear(g.silu(g.linear(g.norm(g.flat(*last, *page))))))
    film = g.op("Mul", g.op("Reshape", film, [0, 96, 1, 1]), 0.5)

    # The port modulates only the maximum and mean; here it is the whole maps.
    def modulate(value: str, start: int, width: int) -> str:
        scale = g.op("Slice", film, [start], [start + width], [1])
        shift = g.op("Slice", film, [start + width], [start + 2 * width], [1])
        return g.op("Add", g.op("Mul", value, g.op("Add", scale, 1.0)), shift)

    maps = [modulate(stages[0], 0, 16), stages[1], modulate(stages[2], 32, 32)]
    features = g.flat(*(value for stage in maps for value in g.max_mean(stage)), *last, *page)
    return g.model(TensorProto.UINT8, ["tiles", TILE, TILE, 3], g.projection(features))


def build_head(weights: dict[str, np.ndarray]) -> onnx.ModelProto:
    g = Graph("head", weights)
    folds = []
    for gain, offset in zip(weights["head.cal_a"], weights["head.cal_b"], strict=True):
        center, scale = (value.reshape(1, -1) for value in g.take(2))
        tiles = g.op("Mul", g.op("Sub", "input", center), scale)
        mean = g.op("ReduceMean", tiles, axes=[0], keepdims=1)
        delta = g.op("Sub", tiles, mean)
        high = g.op("ReduceMax", delta, axes=[0], keepdims=1)
        exponential = g.op("Exp", g.op("Mul", g.op("Sub", delta, high), 2.0))
        average = g.op("Max", g.op("ReduceMean", exponential, axes=[0], keepdims=1), 1e-12)
        soft = g.op("Add", high, g.op("Div", g.op("Log", average), 2.0))
        raw = g.linear(g.concat(soft, high, mean))
        folds.append(g.op("Tanh", g.op("Div", g.op("Add", g.op("Mul", raw, gain), offset), 3.0)))
    return g.model(TensorProto.FLOAT, ["tiles", 131], g.concat(*folds))


BUILDERS = {"struct": build_struct, "turbo": build_turbo, "avx8": build_avx8, "head": build_head}


class Reference:
    """The rebuilt graphs under ONNX Runtime."""

    def __init__(self, models: dict[str, onnx.ModelProto]) -> None:
        self.sessions = {
            name: onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
            for name, model in models.items()
        }

    def features(self, page: np.ndarray) -> np.ndarray:
        height, width = page.shape[:2]
        page = np.pad(page, ((0, max(TILE - height, 0)), (0, max(TILE - width, 0)), (0, 0)), mode="edge")
        starts = [[*range(0, length - TILE, STRIDE), length - TILE] for length in page.shape[:2]]
        tiles = np.stack([page[y : y + TILE, x : x + TILE] for y in starts[0] for x in starts[1]])
        batches = [tiles[index : index + BATCH] for index in range(0, len(tiles), BATCH)]
        return np.concatenate(
            [np.concatenate([self.run(name, batch) for batch in batches]) for name in BACKBONES], axis=1
        )

    def run(self, name: str, value: np.ndarray) -> np.ndarray:
        return self.sessions[name].run(None, {"input": value})[0]


def synthetic_pages() -> dict[str, np.ndarray]:
    """Unaligned, padded, solid and noisy pages."""
    y, x = np.indices((277, 301))
    gray = np.repeat(((x * 5 + y * 7) % 180 + 40)[..., None], 3, axis=2)
    subtle = gray.copy()
    subtle[20:60, 20:60] += (10, 0, -8)
    solid = np.full((512, 512, 3), 255)
    solid[220:320, 220:320] = gray[:100, :100]
    solid[260:276, 260:276] = (220, 30, 40)
    noise = np.random.default_rng(0).integers(0, 256, (90, 120, 3))
    pages = {"gray": gray, "subtle": subtle, "solid margins": solid, "small noise": noise}
    return {name: page.astype(np.uint8) for name, page in pages.items()}


def run_port(model: Path, page: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with TemporaryDirectory() as directory:
        raw = Path(directory) / "page.rgb"
        raw.write_bytes(page.tobytes())
        height, width = page.shape[:2]
        output = subprocess.run([*PORT, model, raw, str(width), str(height)], check=True, stdout=subprocess.PIPE)
    values = np.frombuffer(output.stdout, dtype="<f4")
    return values[:-5].reshape(-1, 131), values[-5:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True, help="ogsox_v2.npz")
    parser.add_argument("--model", type=Path, help="ogsox-v2.mclrpack to compare with the graphs")
    parser.add_argument("--output", type=Path, help="directory to save the rebuilt graphs in")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="largest accepted absolute difference")
    parser.add_argument("pages", type=Path, nargs="*", help="page images; generated pages when omitted")
    args = parser.parse_args()
    if args.model is None and args.output is None:
        parser.error("nothing to do without --model or --output")

    with np.load(args.weights, allow_pickle=False) as arrays:
        weights = dict(arrays)
    models = {name: build(weights) for name, build in BUILDERS.items()}
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, model in models.items():
            onnx.save(model, args.output / f"ogsox_v2_{name}.onnx")
    if args.model is None:
        return

    reference = Reference(models)
    pages = {str(path): np.asarray(Image.open(path).convert("RGB")) for path in args.pages} or synthetic_pages()
    print(f"{'struct':>9} {'turbo':>9} {'avx8':>9} {'head':>9} {'folds':>9}  page")
    worst = 0.0
    for name, page in pages.items():
        features, folds = run_port(args.model, page)
        expected = reference.features(page)
        differences = [np.abs(features[:, part] - expected[:, part]).max() for part in BACKBONES.values()]
        # The head alone on the port's own features, then everything end to end.
        differences.append(np.abs(folds - reference.run("head", features)).max())
        differences.append(np.abs(folds - reference.run("head", expected)).max())
        # NaN must fail the check, so it may not lose a comparison.
        worst = float(np.max([worst, *differences]))
        print(" ".join(f"{value:9.2e}" for value in differences), f" {name}")
    if not worst <= args.tolerance:
        raise SystemExit(f"largest difference {worst:.2e} exceeds {args.tolerance:.2e}")


if __name__ == "__main__":
    main()
