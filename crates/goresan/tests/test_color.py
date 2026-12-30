import lzma
import struct
from pathlib import Path

import numpy as np
import pytest

from goresan import color


@pytest.mark.parametrize(
    ("family", "prediction_type"),
    [("OGSOV", color.OgsovPrediction), ("OGSOX", color.OgsoxPrediction)],
)
def test_color_buffers(
    color_models: dict[str, color.Model],
    family: str,
    prediction_type: type[color.OgsovPrediction | color.OgsoxPrediction],
) -> None:
    model = color_models[family]
    assert model.family == family
    assert model.revision == 1
    rgb = np.random.default_rng(0).integers(0, 256, (32, 35, 3), dtype=np.uint8)
    with pytest.raises(TypeError, match="uint8"):
        model.detect(rgb.astype(np.float32))
    with pytest.raises(ValueError, match="channels"):
        model.detect(rgb[..., 0])

    gray = model.detect(np.full_like(rgb, 127))
    assert isinstance(gray, prediction_type)
    assert gray.fast_gray and not gray.is_color
    assert gray.confidence == pytest.approx(100.0)

    rgba = np.zeros((*rgb.shape[:2], 4), dtype=np.uint8, order="F")
    rgba[..., :3] = rgb
    prediction = model.detect(rgb[:, ::-1])
    assert not prediction.fast_gray
    assert 0.0 <= prediction.confidence <= 100.0
    assert prediction.score == model.detect(rgba[:, ::-1]).score
    if isinstance(prediction, color.OgsovPrediction):
        assert len(prediction.probabilities) == 5
        assert all(0.0 <= probability <= 1.0 for probability in prediction.probabilities)


@pytest.mark.parametrize("channels", [3, 4])
def test_ogsox_v2_gray_checks(ogsox_v2: color.Model, channels: int) -> None:
    assert (ogsox_v2.family, ogsox_v2.revision) == ("OGSOX", 2)

    def detect(ink: tuple[int, int, int], paper: tuple[int, int, int]) -> color.OgsoxV2Prediction:
        page = np.full((64, 80, channels), 99, dtype=np.uint8)
        page[:32, :, :3] = ink
        page[32:, :, :3] = paper
        prediction = ogsox_v2.detect(page)
        assert isinstance(prediction, color.OgsoxV2Prediction)
        assert (prediction.score, *prediction.fold_scores) == (0.0,) * 6
        return prediction

    noise = detect((20, 20, 20), (183, 180, 178))
    assert noise.fast_gray and not noise.is_color and not noise.tinted_gray
    assert noise.confidence == pytest.approx(100.0)

    paper = detect((28, 24, 20), (242, 236, 224))
    assert paper.tinted_gray and not paper.is_color and not paper.fast_gray
    # The verdict it overruled.
    assert 0.0 < paper.confidence < 100.0

    red = detect((20, 20, 20), (230, 20, 20))
    assert red.is_color and not red.fast_gray and not red.tinted_gray


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (struct.pack("<4sI4s", b"MCLR", 1, b"OGSV"), "OGSOV is unusable: .*truncated model header"),
        (
            struct.pack("<4sI4sII", b"MCLR", 1, b"OGSX", 4, 256),
            "OGSOX is unusable: .*unsupported model layout version 4",
        ),
        (
            struct.pack("<4sI4sII", b"MCLR", 1, b"OGX2", 1, 256) + bytes(104_989 * 4 + 4),
            "OGSOX v2 is unusable: .*model file is too large",
        ),
    ],
)
def test_model_errors_name_the_family(tmp_path: Path, data: bytes, message: str) -> None:
    path = tmp_path / "renamed.mclrpack"
    path.write_bytes(data)
    with pytest.raises(RuntimeError, match=rf"^{message}"):
        color.load_model(path)


def test_model_pack_rejects_incomplete_or_extra_compressed_data(tmp_path: Path) -> None:
    path = tmp_path / "ogsox.mclrpack"
    header = struct.pack("<4sI4sII", b"MCLR", 1, b"OGSX", 3, 256)
    payload = lzma.compress(bytes(5 * 7282 * 4) + struct.pack("<II", 1, 256**3), check=lzma.CHECK_CRC32)
    for invalid, message in (
        (payload[:-1], "invalid compressed payload"),
        (payload + b"extra", "trailing bytes after compressed payload"),
    ):
        path.write_bytes(header + invalid)
        with pytest.raises(RuntimeError, match=rf"^OGSOX is unusable: .*{message}"):
            color.load_model(path)
