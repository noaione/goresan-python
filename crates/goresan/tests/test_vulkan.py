from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from goresan import color, deblur, gpu, gray_shades, levels, peaks, posterize


@pytest.fixture(scope="module")
def device() -> gpu.Device:
    if not gpu.is_built():
        pytest.skip("requires a Vulkan-enabled wheel")
    try:
        return gpu.Device()
    except RuntimeError as error:
        reason = str(error)
        unavailable = (
            "could not load Vulkan:",
            "no Vulkan 1.1 compute device",
            "Vulkan returned Unable to find a Vulkan driver",
        )
        if not reason.startswith(unavailable):
            raise
        pytest.skip(reason)


def test_cpu_build_reports_vulkan_status() -> None:
    if gpu.is_built():
        return
    with pytest.raises(RuntimeError, match="built without the vulkan feature"):
        gpu.Device()


@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize("depth", [8, 10, 16])
def test_integer_chain(device: gpu.Device, channels: int | None, depth: int) -> None:
    shape = (7, 13) if channels is None else (7, 13, channels)
    dtype = np.uint8 if depth == 8 else np.uint16
    source = np.random.default_rng(0).integers(0, 1 << depth, size=shape, dtype=dtype)[:, ::-1]
    depth_arg = None if depth == 8 else depth
    original = device.upload(source, bit_depth=depth_arg)
    assert original.bit_depth == depth
    leveled = levels.apply(original, black=12, white=(1 << depth) - 8, gamma=1.3)
    reduced = posterize.apply(leveled, bits=4, method=posterize.Method.EVENLY_SPACED)

    expected = levels.apply(source, bit_depth=depth_arg, black=12, white=(1 << depth) - 8, gamma=1.3)
    expected = posterize.apply(expected, bit_depth=depth_arg, bits=4)
    actual = device.download(reduced)
    assert isinstance(actual, memoryview)
    assert actual.shape == shape
    assert actual.format == ("B" if depth == 8 else "H")
    np.testing.assert_array_equal(device.download(original), source)
    np.testing.assert_array_equal(actual, expected)


def test_subsampled_yuv_and_peak_levels(device: gpu.Device) -> None:
    y = np.tile(np.array([12, 12, 36, 128, 235], dtype=np.uint8), (3, 1))
    u = np.arange(6, dtype=np.uint8).reshape((2, 3)) * 30
    v = 255 - u
    source = (y, u, v)
    original = device.upload(source)
    stats = peaks.analyze(original, options=peaks.PeakOptions(median_filter=False))
    leveled = levels.apply(original, stats=stats, auto_gamma=True, peak_offset=2)
    expected = levels.apply(source, stats=stats, auto_gamma=True, peak_offset=2)
    actual = device.download(leveled)
    assert isinstance(expected, tuple)
    assert isinstance(actual, tuple)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_device_rejects_invalid_operations(device: gpu.Device) -> None:
    source = device.upload(np.zeros((1, 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="different Vulkan device"):
        gpu.Device().download(source)
    with pytest.raises(ValueError, match="bit_depth"):
        levels.apply(source, bit_depth=10)
    with pytest.raises(ValueError, match="bit_depth"):
        peaks.analyze(source, bit_depth=10)
    float_frame = device.upload(np.zeros((1, 1), dtype=np.float32))
    with pytest.raises(TypeError, match="integer samples"):
        levels.apply(float_frame)
    with pytest.raises(TypeError, match="integer samples"):
        gray_shades.analyze(float_frame)
    with pytest.raises(TypeError, match="integer samples"):
        posterize.apply(float_frame, bits=2)
    for invalid in (-0.5, np.nan, 1.5):
        rgb = device.upload(np.full((1, 1, 3), invalid, dtype=np.float32))
        with pytest.raises(ValueError, match="RGB samples"):
            deblur.apply(rgb)
    wide_rgb = device.upload(np.full((1, 1, 3), 1024, dtype=np.uint16), bit_depth=10)
    with pytest.raises(ValueError, match="RGB samples"):
        deblur.apply(wide_rgb)


def test_shared_device_submissions(device: gpu.Device) -> None:
    source = np.arange(91, dtype=np.uint8).reshape((7, 13))
    frame = device.upload(source)
    shared = levels.apply(frame, black=5)
    expected = levels.apply(source, black=5)

    def mapped(black: int) -> None:
        np.testing.assert_array_equal(device.download(shared), expected)
        actual = device.download(levels.apply(frame, black=black))
        np.testing.assert_array_equal(actual, levels.apply(source, black=black))
        assert gray_shades.analyze(shared).shades[0].count == 6

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(mapped, range(8)))


@pytest.mark.parametrize("depth", [8, 10, 16])
@pytest.mark.parametrize("color", ["gray", "rgb", "yuv"])
def test_histogram_filters(device: gpu.Device, depth: int, color: str) -> None:
    rows, cols = np.indices((33, 17))
    dtype = np.uint8 if depth == 8 else np.uint16
    source = (((rows % 7) * 6 + (cols % 5) * 19) << (depth - 8)).astype(dtype)
    source[::2, :] = (1 << depth) - 1
    if color == "rgb":
        image = np.stack((source, source[::-1], source[:, ::-1]), axis=-1)[:, ::-1]
    elif color == "yuv":
        image = (source, source[::2, ::2], source[::-2, ::2])
    else:
        image = source
    depth_arg = None if depth == 8 else depth
    frame = device.upload(image, bit_depth=depth_arg)
    actual_shades = gray_shades.analyze(frame, threshold=0.0)
    expected_shades = gray_shades.analyze(image, threshold=0.0, bit_depth=depth_arg)
    assert actual_shades.bit_depth == expected_shades.bit_depth
    assert [(s.shade, s.count, s.percentage) for s in actual_shades.shades] == [
        (s.shade, s.count, s.percentage) for s in expected_shades.shades
    ]
    keys = ("black", "white", "black_found", "white_found", "darkest_gray", "bit_depth")
    for median in (False, True):
        options = peaks.PeakOptions(median_filter=median)
        actual_stats = peaks.analyze(frame, options=options)
        expected_stats = peaks.analyze(image, options=options, bit_depth=depth_arg)
        assert tuple(getattr(actual_stats, key) for key in keys) == tuple(getattr(expected_stats, key) for key in keys)

    method = posterize.Method.LLOYD_MAX
    actual = device.download(posterize.apply(frame, shades=actual_shades, method=method))
    expected = posterize.apply(image, shades=expected_shades, method=method, bit_depth=depth_arg)
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(got, want)
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("method", list(deblur.Method))
@pytest.mark.parametrize("depth", [8, 10, 16, 32])
@pytest.mark.parametrize("color", ["gray", "rgb", "yuv"])
def test_deblur_formats(device: gpu.Device, method: deblur.Method, depth: int, color: str) -> None:
    rng = np.random.default_rng(14)
    dims = (9, 17, 3) if color == "rgb" else (9, 17)
    if depth == 32:
        source = rng.random(dims, dtype=np.float32)
    else:
        dtype = np.uint8 if depth == 8 else np.uint16
        source = rng.integers(0, 1 << depth, size=dims, dtype=dtype)
    image = (source, source[::2, ::2], source[::-2, ::2]) if color == "yuv" else source[:, ::-1]
    depth_arg = depth if depth in (10, 16) else None
    original = device.upload(image, bit_depth=depth_arg)
    restored = deblur.apply(original, method=method, overshoot=3.5, iterations=3)
    assert restored.bit_depth == depth
    actual = device.download(restored)
    expected = deblur.apply(image, method=method, overshoot=3.5, iterations=3, bit_depth=depth_arg)
    tolerance = 2e-6 if depth == 32 else 1
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        np.testing.assert_allclose(np.asarray(actual[0]), np.asarray(expected[0]), atol=tolerance, rtol=0)
        for got, want in zip(actual[1:], expected[1:], strict=True):
            np.testing.assert_array_equal(got, want)
    else:
        assert isinstance(actual, memoryview)
        assert actual.shape == source.shape
        assert actual.format == {8: "B", 10: "H", 16: "H", 32: "f"}[depth]
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=tolerance, rtol=0)


@pytest.mark.parametrize("kind", ["gray", "near_gray", "gradient", "spot_color", "noise"])
@pytest.mark.parametrize("channels", [3, 4])
def test_color_predictions_match_cpu(
    device: gpu.Device, color_models: dict[str, color.Model], kind: str, channels: int
) -> None:
    if kind in ("gradient", "spot_color"):
        # Overlapping tiles and rows whose RGB data needs padding.
        height, width = 517, 529
    else:
        height, width = 29, 37
    rng = np.random.default_rng(63)
    y, x = np.indices((height, width))
    gray = ((17 * x + 31 * y) % 255).astype(np.uint8)
    if kind == "gray":
        rgb = np.repeat(gray[..., None], 3, axis=-1)
    elif kind == "near_gray":
        rgb = np.stack((gray, gray + 1, gray), axis=-1)
    elif kind == "gradient":
        rgb = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8)
    elif kind == "spot_color":
        rgb = np.repeat(gray[..., None], 3, axis=-1)
        rgb[height // 3 : height // 2, width // 3 : width // 2] = (220, 45, 70)
    else:
        rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    if channels == 4:
        alpha = rng.integers(0, 256, (height, width, 1), dtype=np.uint8)
        rgb = np.concatenate((rgb, alpha), axis=-1)
    image = rgb[:, ::-1]
    resident = device.upload(image)
    for model in color_models.values():
        expected = model.detect(image)
        actual = model.detect(resident)
        assert actual.fast_gray == expected.fast_gray == (kind == "gray")
        assert actual.is_color == expected.is_color
        assert actual.score == expected.score
        assert actual.confidence == expected.confidence
        if isinstance(expected, color.OgsovPrediction):
            assert isinstance(actual, color.OgsovPrediction)
            assert actual.probabilities == expected.probabilities


def test_color_vulkan_formats(device: gpu.Device, color_models: dict[str, color.Model]) -> None:
    ogsov = color_models["OGSOV"]
    gray = device.upload(np.zeros((1, 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="RGB or RGBA"):
        ogsov.detect(gray)
    wide = device.upload(np.zeros((1, 1, 3), dtype=np.uint16), bit_depth=10)
    with pytest.raises(ValueError, match="uint8"):
        color_models["OGSOX"].detect(wide)
    small_rgb = device.upload(np.zeros((1, 1, 3), dtype=np.uint8))
    assert ogsov.detect(small_rgb).fast_gray
    tiny_color = device.upload(np.array([[[0, 1, 2]]], dtype=np.uint8))
    with pytest.raises(ValueError, match="needs more than 17 pixels"):
        ogsov.detect(tiny_color)


def test_ogsox_v2_needs_decoded_pixels(device: gpu.Device, ogsox_v2: color.Model) -> None:
    resident = device.upload(np.zeros((8, 8, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="CPU only"):
        ogsox_v2.detect(resident)
