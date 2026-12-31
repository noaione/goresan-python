# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx>=1.17", "onnxruntime>=1.20", "pillow>=11"]
# ///
"""Synthetic sensitivity benchmark for OGSOX v2.

Generates edge-case and boundary-sensitive pages aimed at exposing rounding,
lane-indexing, solid-block, border-reflection, FMA, and threshold-flip bugs
when changing OGSOX v2 kernels. Compares the Rust port against the original
ChromaClassifier ONNX graphs when available, or the rebuilt ONNX Runtime
graphs from `ogsox_v2_onnx.py` when given `ogsox_v2.npz`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ogsox_v2_onnx as ref

# Matches DEFAULT_THRESHOLDS["baseline"] in ChromaClassifier.
THRESHOLD = -0.804_276
TINT_RESCUE = 0.75

_CHROMA_BACKBONES: tuple[tuple[str, str, str, str], ...] = (
    ("struct_v2_student_b32.onnx", "rgb_patch", "color_logit", "patch_embedding"),
    ("turbo1ms_student.onnx", "rgb_01", "color_logit", "patch_embedding_64"),
    ("avx8_lin1x1_b32.onnx", "rgb_01", "color_logit", "patch_embedding_32"),
)
_CHROMA_HEAD = "head_bg_contrast_lse_5folds.onnx"


def _tile_overlap(rgb_u8: np.ndarray, tile: int = ref.TILE, stride: int = ref.STRIDE) -> np.ndarray:
    """Slice RGB uint8[H, W, 3] into overlapping 256x256 tiles covering every pixel."""
    h, w, _ = rgb_u8.shape
    if h < tile or w < tile:
        rgb_u8 = np.pad(rgb_u8, ((0, max(tile - h, 0)), (0, max(tile - w, 0)), (0, 0)), mode="edge")
        h, w, _ = rgb_u8.shape
    ys = list(range(0, max(1, h - tile + 1), stride))
    if ys[-1] != h - tile:
        ys.append(h - tile)
    xs = list(range(0, max(1, w - tile + 1), stride))
    if xs[-1] != w - tile:
        xs.append(w - tile)
    patches = np.empty((len(ys) * len(xs), tile, tile, 3), dtype=np.uint8)
    idx = 0
    for y in ys:
        for x in xs:
            patches[idx] = rgb_u8[y : y + tile, x : x + tile]
            idx += 1
    return patches


class ChromaReference:
    """Run the four original ChromaClassifier ONNX graphs directly."""

    def __init__(self, weights_dir: Path, *, batch_size: int = ref.BATCH, num_threads: int = 1) -> None:
        self.batch_size = batch_size
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads > 0:
            opts.intra_op_num_threads = num_threads
            opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]

        self._backbones: list[tuple[str, str, str, ort.InferenceSession]] = []
        for filename, input_name, logit_out, emb_out in _CHROMA_BACKBONES:
            path = weights_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"missing ONNX backbone weight: {path}")
            sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
            self._backbones.append((input_name, logit_out, emb_out, sess))

        head_path = weights_dir / _CHROMA_HEAD
        if not head_path.is_file():
            raise FileNotFoundError(f"missing ONNX page head weight: {head_path}")
        self._head = ort.InferenceSession(str(head_path), sess_options=opts, providers=providers)

    def features(self, page: np.ndarray) -> np.ndarray:
        patches = _tile_overlap(page)
        n_patches = patches.shape[0]
        chunks: list[list[np.ndarray]] = [[] for _ in self._backbones]
        for start in range(0, n_patches, self.batch_size):
            batch = np.ascontiguousarray(
                patches[start : start + self.batch_size].transpose(0, 3, 1, 2),
                dtype=np.float32,
            )
            batch *= np.float32(1.0 / 255.0)
            for idx, (input_name, logit_out, emb_out, sess) in enumerate(self._backbones):
                logit, emb = sess.run([logit_out, emb_out], {input_name: batch})
                vec = np.concatenate(
                    [np.asarray(emb, dtype=np.float32), np.asarray(logit, dtype=np.float32).reshape(-1, 1)],
                    axis=1,
                )
                chunks[idx].append(np.nan_to_num(vec, nan=0.0, posinf=65000.0, neginf=-65000.0))
        return np.ascontiguousarray(
            np.concatenate([np.concatenate(c, axis=0) for c in chunks], axis=1),
            dtype=np.float32,
        )

    def run(self, name: str, value: np.ndarray) -> np.ndarray:
        if name != "head":
            raise ValueError(f"unexpected session name: {name}")
        fold_scores = self._head.run(["fold_scores"], {"patch_vectors": value[None, :, :]})[0]
        return np.asarray(fold_scores[0], dtype=np.float32)


def _load_reference(weights: Path) -> tuple[str, ChromaReference | ref.Reference]:
    if weights.is_dir() and (weights / _CHROMA_BACKBONES[0][0]).is_file():
        return "chroma-onnx", ChromaReference(weights)
    nested = weights / "ChromaClassifier"
    if nested.is_dir() and (nested / _CHROMA_BACKBONES[0][0]).is_file():
        return "chroma-onnx", ChromaReference(nested)
    npz_path = weights / "ogsox_v2.npz" if weights.is_dir() else weights
    with np.load(npz_path, allow_pickle=False) as arrays:
        loaded = dict(arrays)
    models = {name: build(loaded) for name, build in ref.BUILDERS.items()}
    return "rebuilt-onnx", ref.Reference(models)


def _base_gray(height: int, width: int) -> np.ndarray:
    y, x = np.indices((height, width))
    g = ((x * 5 + y * 7) % 180 + 40).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def _find_threshold_page(reference: ChromaReference | ref.Reference, target: float, mode: str) -> np.ndarray:
    """Tune a synthetic page close to `target` score using the ONNX reference."""
    if mode == "spot":
        base = _base_gray(256, 256)

        def make(size: int) -> np.ndarray:
            page = base.copy()
            if size > 0:
                patch = page[20 : 20 + size, 20 : 20 + size].astype(np.int16)
                patch[..., 0] = np.clip(patch[..., 0] + 9, 0, 255)
                patch[..., 2] = np.clip(patch[..., 2] - 7, 0, 255)
                page[20 : 20 + size, 20 : 20 + size] = patch.astype(np.uint8)
            return page

        best = (float("inf"), make(0))
        lo, hi = 0, 128
        for _ in range(10):
            mid = (lo + hi) // 2
            page = make(mid)
            score = float(reference.run("head", reference.features(page)).mean())
            dist = abs(score - target)
            if dist < best[0]:
                best = (dist, page)
            if score < target:
                lo = mid + 1
            else:
                hi = mid - 1
        # Probe neighbors around the best size for the closest hit.
        for candidate in range(max(0, lo - 3), min(129, lo + 4)):
            page = make(candidate)
            score = float(reference.run("head", reference.features(page)).mean())
            dist = abs(score - target)
            if dist < best[0]:
                best = (dist, page)
        return best[1]

    if mode == "tint":
        y, x = np.indices((256, 256))
        ink = ((x + y) % 3 == 0) & (y < 128)

        def make(delta: int) -> np.ndarray:
            page = np.empty((256, 256, 3), dtype=np.uint8)
            page[:] = (242, 242 - max(0, delta // 2), 242 - delta)
            page[ink] = (32, 32 - max(0, delta // 4), max(0, 32 - delta // 2))
            return page

        best = (float("inf"), make(8))
        for delta in range(1, 25):
            page = make(delta)
            score = float(reference.run("head", reference.features(page)).mean())
            dist = abs(score - target)
            if dist < best[0]:
                best = (dist, page)
        return best[1]

    if mode == "gradient":
        y, x = np.indices((256, 256))
        g = ((x * 3 + y * 5) % 160 + 50).astype(np.float32)

        def make(amp: float) -> np.ndarray:
            wave = np.sin(x * 0.05) * np.cos(y * 0.05) * amp
            page = np.empty((256, 256, 3), dtype=np.uint8)
            page[..., 0] = np.clip(np.rint(g + wave), 0, 255).astype(np.uint8)
            page[..., 1] = np.clip(np.rint(g), 0, 255).astype(np.uint8)
            page[..., 2] = np.clip(np.rint(g - wave * 0.7), 0, 255).astype(np.uint8)
            return page

        best = (float("inf"), make(4.0))
        lo, hi = 0.0, 12.0
        for _ in range(14):
            mid = (lo + hi) * 0.5
            page = make(mid)
            score = float(reference.run("head", reference.features(page)).mean())
            dist = abs(score - target)
            if dist < best[0]:
                best = (dist, page)
            if score < target:
                lo = mid
            else:
                hi = mid
        return best[1]

    raise ValueError(f"unknown mode: {mode}")


def _periodic_tex(height: int, width: int, k: int, amp: int, channel: int) -> np.ndarray:
    y, x = np.indices((height, width))
    base = 180 + ((np.sin(2.0 * np.pi * x / k) + np.cos(2.0 * np.pi * y / k)) * 20).astype(np.int16)
    page = np.repeat(np.clip(base, 0, 255)[..., None], 3, axis=2).astype(np.int16)
    shift = (np.sin(2.0 * np.pi * (x + y) / (k * 2)) * amp).astype(np.int16)
    page[..., channel] = np.clip(page[..., channel] + shift, 0, 255)
    return page.astype(np.uint8)


def build_pages(reference: ChromaReference | ref.Reference) -> dict[str, np.ndarray]:
    pages: dict[str, np.ndarray] = {}

    # 1. Decision boundary pages tuned against the model.
    pages["thresh_spot"] = _find_threshold_page(reference, THRESHOLD, "spot")
    pages["thresh_gradient"] = _find_threshold_page(reference, THRESHOLD, "gradient")
    pages["tint_rescue_edge"] = _find_threshold_page(reference, TINT_RESCUE, "tint")

    # 2. Extreme mean_high_pass ~= 0 (125x amplification in StructV2 stem_input).
    flat_block = np.full((256, 256, 3), 128, dtype=np.uint8)
    flat_block[120:124, 120:124] = (129, 128, 128)
    pages["flat_1blk_1lsb"] = flat_block

    flat_px = np.full((256, 256, 3), 128, dtype=np.uint8)
    flat_px[123, 123] = (129, 128, 128)  # quarter q3, pixel (3,3)
    pages["flat_1px_q3_1lsb"] = flat_px

    # 3. Every 4x4 lane / quarter position tested with a single 1-LSB pixel.
    corners = np.full((256, 256, 3), 140, dtype=np.uint8)
    for idx, (dy, dx, ch) in enumerate([(0, 0, 0), (0, 3, 1), (3, 0, 2), (3, 3, 0), (1, 2, 2)]):
        by, bx = 32 + idx * 16, 32 + idx * 24
        corners[by + dy, bx + dx, ch] += 1
    pages["stem_lane_1lsb"] = corners

    # 4. High-frequency cancellation (huge opposing max_d/min_d, quarter_mid near 0).
    y, x = np.indices((256, 256))
    checker = np.where(((x + y) & 1) == 0, 250, 5).astype(np.uint8)
    qcancel = np.stack([checker, (255 - checker).astype(np.uint8), checker], axis=2)
    qcancel[64:68, 64:68, 0] = np.clip(qcancel[64:68, 64:68, 0].astype(np.int16) + 1, 0, 255).astype(np.uint8)
    pages["quarter_cancel"] = qcancel

    # 5. Micro-noise keeping activations unsaturated around 0 / ReLU / tanh.
    rng = np.random.default_rng(42)
    micro = np.full((256, 256, 3), 128, dtype=np.int16)
    micro += rng.integers(-2, 3, size=(256, 256, 3), dtype=np.int16)
    pages["micro_noise_unsat"] = np.clip(micro, 0, 255).astype(np.uint8)

    # 6. High-frequency alternating black/white with 1-LSB chroma bias.
    bw = np.where(((x ^ y) & 1) == 0, 0, 255).astype(np.uint8)
    bw_bias = np.repeat(bw[..., None], 3, axis=2)
    bw_bias[0:256:4, 0:256:4, 1] = np.where(bw[0:256:4, 0:256:4] == 0, 1, 254)
    pages["bw_checker_1lsb"] = bw_bias

    # 7. Border/reflection sensitivity (top, bottom, left, right, corners).
    border = _base_gray(256, 256)
    border[0, :, 0] = np.clip(border[0, :, 0].astype(np.int16) + 12, 0, 255)
    border[-1, :, 2] = np.clip(border[-1, :, 2].astype(np.int16) + 12, 0, 255)
    border[:, 0, 1] = np.clip(border[:, 0, 1].astype(np.int16) + 12, 0, 255)
    border[:, -1, 0] = np.clip(border[:, -1, 0].astype(np.int16) - 12, 0, 255)
    pages["border_1px_tint"] = border

    # 8. Unaligned size wrapping the 64-block ring across 4+ tile rows.
    wrap = _base_gray(901, 301)
    wrap[890:901, 290:301, 0] = np.clip(wrap[890:901, 290:301, 0].astype(np.int16) + 14, 0, 255)
    wrap[4:8, 4:8, 2] = np.clip(wrap[4:8, 4:8, 2].astype(np.int16) + 10, 0, 255)
    pages["unaligned_ring_wrap"] = wrap

    # 9. Single subtle outlier tile on a large page (Head softmax peak).
    outlier = _base_gray(1024, 1024)
    outlier[980:992, 980:992, 0] = np.clip(outlier[980:992, 980:992, 0].astype(np.int16) + 11, 0, 255)
    outlier[980:992, 980:992, 2] = np.clip(outlier[980:992, 980:992, 2].astype(np.int16) - 8, 0, 255)
    pages["head_single_outlier"] = outlier

    # 10. Tiny edge-padded page (17x13 -> 256x256).
    tiny = _base_gray(13, 17)
    tiny[6:9, 8:11] = (140, 128, 120)
    pages["tiny_padded_13x17"] = tiny

    # 11. Periodic low-amplitude textures (same family as sandbox/tex-k8-amp4-green.png).
    pages["tex_k4_amp1_g"] = _periodic_tex(256, 256, 4, 1, 1)
    pages["tex_k8_amp2_g"] = _periodic_tex(256, 256, 8, 2, 1)
    pages["tex_k8_amp4_r"] = _periodic_tex(256, 256, 8, 4, 0)

    # 12. Subtle 1-LSB gradient over the whole tile.
    gy, gx = np.indices((256, 256))
    ramp = ((gx + gy) // 2).astype(np.uint8)
    subtle_ramp = np.stack(
        [ramp, np.clip(ramp.astype(np.int16) + 1, 0, 255).astype(np.uint8), ramp],
        axis=2,
    )
    pages["ramp_1lsb_green"] = subtle_ramp

    return pages


def verdict(score: float) -> bool:
    logit = lambda s: float(np.arctanh(np.clip(s, -0.99999, 0.99999)))
    dist = logit(score) - logit(THRESHOLD)
    scale = 2.0 if dist >= 0.0 else -0.65
    conf = min(dist / scale, 1.0) * 100.0 if np.isfinite(score) else 0.0
    return score >= THRESHOLD or conf < 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="ChromaClassifier ONNX directory, parent containing it, or ogsox_v2.npz",
    )
    parser.add_argument("--model", type=Path, required=True, help="ogsox-v2.mclrpack")
    parser.add_argument("--port-exe", type=Path, help="prebuilt ogsox_v2_features binary")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-3,
        help="largest accepted absolute feature/fold diff",
    )
    parser.add_argument("--save-json", type=Path, help="save results JSON for before/after comparison")
    parser.add_argument("--compare-json", type=Path, help="compare against a saved baseline JSON")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="extra image files to include")
    parser.add_argument(
        "--extra-rgb",
        type=str,
        nargs="*",
        default=[],
        help="extra raw RGB files as path:WxH",
    )
    args = parser.parse_args()

    if args.port_exe is not None:
        ref.PORT = [str(args.port_exe)]

    ref_kind, reference = _load_reference(args.weights)
    print(f"reference: {ref_kind} ({args.weights})")

    pages = build_pages(reference)
    for path in args.extra:
        pages[path.name] = np.asarray(Image.open(path).convert("RGB"))
    for spec in args.extra_rgb:
        raw_path, dims = spec.rsplit(":", 1)
        width, height = (int(part) for part in dims.lower().split("x", 1))
        path = Path(raw_path)
        pages[path.name] = np.fromfile(path, dtype=np.uint8).reshape(height, width, 3)

    baseline = None
    if args.compare_json is not None:
        baseline = json.loads(args.compare_json.read_text(encoding="utf-8"))

    print(
        f"{'page':<22} {'struct':>9} {'turbo':>9} {'avx8':>9} {'head':>9} {'folds':>9} "
        f"{'score':>10} {'d_thr':>9} {'flip':>5} {'ms':>7}"
    )
    worst = 0.0
    flips = 0
    results: dict[str, dict[str, object]] = {}

    for name, page in pages.items():
        t0 = time.perf_counter()
        features, folds = ref.run_port(args.model, page)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        expected = reference.features(page)
        expected_folds = reference.run("head", expected)

        diffs = [float(np.abs(features[:, part] - expected[:, part]).max()) for part in ref.BACKBONES.values()]
        head_diff = float(np.abs(folds - reference.run("head", features)).max())
        folds_diff = float(np.abs(folds - expected_folds).max())
        all_diffs = [*diffs, head_diff, folds_diff]
        worst = float(np.max([worst, *all_diffs]))

        port_score = float(folds.mean())
        ref_score = float(expected_folds.mean())
        flip = verdict(port_score) != verdict(ref_score)
        if flip:
            flips += 1

        results[name] = {
            "struct": diffs[0],
            "turbo": diffs[1],
            "avx8": diffs[2],
            "head": head_diff,
            "folds": folds_diff,
            "score": port_score,
            "ref_score": ref_score,
            "score_diff": abs(port_score - ref_score),
            "ms": dt_ms,
            "flip": flip,
        }

        extra = ""
        if baseline is not None and name in baseline:
            b = baseline[name]
            ds = abs(port_score - float(b["score"]))
            speedup = float(b["ms"]) / max(dt_ms, 1e-9)
            extra = f"  | vs_base ds={ds:.2e} {speedup:.2f}x"

        print(
            f"{name:<22} {diffs[0]:9.2e} {diffs[1]:9.2e} {diffs[2]:9.2e} {head_diff:9.2e} {folds_diff:9.2e} "
            f"{port_score:10.6f} {port_score - THRESHOLD:+9.5f} {'FLIP' if flip else 'ok':>5} {dt_ms:7.1f}{extra}"
        )

    print(f"\nworst diff: {worst:.2e}  verdict flips vs ONNX: {flips}")
    if args.save_json is not None:
        args.save_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if flips > 0 or not worst <= args.tolerance:
        raise SystemExit(f"failed: worst={worst:.2e} (tol={args.tolerance:.2e}), flips={flips}")


if __name__ == "__main__":
    main()
