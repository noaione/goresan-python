"""Type stubs for the goresan native extension module.

The spread declarations originate in mangaspreads (c) 2026-present noaione.
The source is licensed under MPL 2.0.
"""

from __future__ import annotations

from collections.abc import Buffer, Iterable, Mapping, Sequence
from os import PathLike
from typing import Any

from ._frame import FilteredFrame, Frame, GambaranImage

__version__: str
EDGE_BAND: int
"""Columns kept per page side."""
WORK_H: int
"""Height every page is compared at."""

class DetectionParams:
    max_distinct: float
    max_seam_ratio: float
    min_coverage: float
    min_segments: int
    height_tol: float
    min_macro_std: float
    """The smoothed seam strip must vary at least this much."""
    min_corr: float
    """Minimum median correlation of the seam detail (hatched seams are exempt)."""

    def __init__(
        self,
        *,
        max_distinct: float = 0.7,
        max_seam_ratio: float = 2.5,
        min_coverage: float = 0.05,
        min_segments: int = 3,
        height_tol: float = 0.02,
        min_macro_std: float = 6.0,
        min_corr: float = 0.25,
    ) -> None: ...

class EdgeFeatures:
    """Edge bands of one page (a few tens of KB instead of the image)."""

    def __init__(
        self,
        height: int,
        width: int,
        paper: float,
        left: bytes,
        right: bytes,
        left_has_panel_border: bool = False,
        right_has_panel_border: bool = False,
    ) -> None: ...
    @property
    def height(self) -> int: ...
    @property
    def width(self) -> int: ...
    @property
    def paper(self) -> float:
        """Brightness of blank paper on this page."""
    @property
    def portrait(self) -> bool: ...
    @property
    def left_has_panel_border(self) -> bool:
        """A straight vertical panel frame runs along the inner left margin."""
    @property
    def right_has_panel_border(self) -> bool: ...
    @property
    def left(self) -> bytes:
        """Little-endian float32, column-major (`EDGE_BAND` columns of `WORK_H` rows)."""
    @property
    def right(self) -> bytes: ...
    def __getnewargs__(self) -> tuple[int, int, float, bytes, bytes, bool, bool]: ...

class SeamScore:
    is_spread: bool
    reason: str
    seam_ratio: float
    """Seam difference / in-page column difference (~1 = seamless)."""
    corr: float
    coverage: float
    segments: int
    distinct: float
    """Seam fit / best fit with any other page; NaN when not computed."""
    mad: float
    trim_left: int
    """Columns trimmed from the left page's inner edge for the best fit."""
    trim_right: int

class SpreadResult:
    first: int
    second: int
    left: int
    right: int
    forced: bool
    score: SeamScore | None

# A uint8 buffer of any layout (e.g. numpy) shaped (H, W) or (H, W, 1 | 3 | 4).
type _Pixels = Buffer

def edge_features(image: _Pixels) -> EdgeFeatures: ...
def compute_features(pages: Mapping[int, _Pixels], *, threads: int | None = None) -> dict[int, EdgeFeatures]: ...
def score_seam(left: _Pixels, right: _Pixels, *, params: DetectionParams | None = None) -> SeamScore: ...
def detect_spreads(
    pages: Mapping[int, _Pixels],
    *,
    rtl: bool = False,
    pairs: Sequence[tuple[int, int]] = (),
    detect: bool = True,
    threads: int | None = None,
    params: DetectionParams | None = None,
) -> list[SpreadResult]: ...
def detect_from_features(
    features: Mapping[int, EdgeFeatures | None],
    *,
    rtl: bool = False,
    pairs: Sequence[tuple[int, int]] = (),
    detect: bool = True,
    params: DetectionParams | None = None,
) -> list[SpreadResult]: ...

class OgsovPrediction:
    score: float
    is_color: bool
    confidence: float
    fast_gray: bool
    @property
    def probabilities(self) -> tuple[float, float, float, float, float]: ...

class OgsoxPrediction:
    score: float
    is_color: bool
    confidence: float
    fast_gray: bool

class OgsoxV2Prediction:
    @property
    def score(self) -> float: ...
    @property
    def is_color(self) -> bool: ...
    @property
    def confidence(self) -> float: ...
    @property
    def fast_gray(self) -> bool: ...
    @property
    def tinted_gray(self) -> bool: ...
    @property
    def fold_scores(self) -> tuple[float, float, float, float, float]: ...

class Model:
    @property
    def family(self) -> str: ...
    @property
    def revision(self) -> int: ...
    def detect(self, image: Buffer | GpuFrame) -> OgsovPrediction | OgsoxPrediction | OgsoxV2Prediction: ...

def load_model(path: str | PathLike[str]) -> Model: ...

class PeakOptions:
    def __init__(
        self,
        *,
        upper_limit: int = 64,
        median_filter: bool = True,
        peak_percentage: float | None = 0.25,
        peak_prominence: float | None = None,
        skip_white: bool = False,
    ) -> None: ...
    @property
    def upper_limit(self) -> int: ...
    @property
    def median_filter(self) -> bool: ...
    @property
    def peak_percentage(self) -> float | None: ...
    @property
    def peak_prominence(self) -> float | None: ...
    @property
    def skip_white(self) -> bool: ...

class PeakStats:
    @property
    def black(self) -> int: ...
    @property
    def white(self) -> int: ...
    @property
    def black_found(self) -> bool: ...
    @property
    def white_found(self) -> bool: ...
    @property
    def darkest_gray(self) -> int: ...
    @property
    def bit_depth(self) -> int: ...
    @property
    def book_peak_used(self) -> bool: ...
    @property
    def level_eligible(self) -> bool | None: ...

class GrayShade:
    @property
    def shade(self) -> int: ...
    @property
    def count(self) -> int: ...
    @property
    def percentage(self) -> float: ...

class GrayShades:
    @property
    def bit_depth(self) -> int: ...
    @property
    def shades(self) -> list[GrayShade]: ...
    def __len__(self) -> int: ...

def analyze_peaks(
    image: Frame | GpuFrame | GambaranImage, *, bit_depth: int | None = None, options: PeakOptions | None = None
) -> PeakStats: ...
def resolve_book_peaks(
    stats: Iterable[PeakStats],
    *,
    levelling_lower_limit: int = 8,
    levelling_upper_limit: int = 55,
    book_peak_tolerance: int = 6,
    peak_offset: int = 0,
) -> list[PeakStats]: ...
def analyze_gray_shades(
    image: Frame | GpuFrame | GambaranImage, *, bit_depth: int | None = None, threshold: float = 0.01
) -> GrayShades: ...

class Resolution:
    @property
    def size(self) -> int: ...
    @property
    def confidence(self) -> float: ...

class Detection:
    @property
    def widths(self) -> list[Resolution]: ...
    @property
    def heights(self) -> list[Resolution]: ...

def detect_resolution(
    image: Frame | GambaranImage,
    *,
    bit_depth: int | None = None,
    method: str = "sign",
    range: int = 12,
    threshold: float | None = None,
    threads: int = 0,
) -> Detection: ...

class Device:
    def __init__(self, device_index: int = 0) -> None: ...
    @property
    def name(self) -> str: ...
    def upload(self, image: Frame | GambaranImage, *, bit_depth: int | None = None) -> GpuFrame: ...
    def download(self, frame: GpuFrame) -> FilteredFrame | Any: ...

class GpuFrame:
    @property
    def bit_depth(self) -> int: ...

def vulkan_is_built() -> bool: ...
def apply_levels(
    image: Frame | GpuFrame | GambaranImage,
    bit_depth: int | None,
    endpoints: tuple[float | None, float | None],
    gamma: float,
    peak_offset: int,
    auto_gamma: bool,
    stats: PeakStats | None,
) -> FilteredFrame | GpuFrame | GambaranImage: ...
def apply_posterize(
    image: Frame | GpuFrame | GambaranImage,
    *,
    bits: int | None = None,
    method: int = 0,
    shades: GrayShades | None = None,
    bit_depth: int | None = None,
) -> FilteredFrame | GpuFrame | GambaranImage: ...
def apply_deblur(
    image: Frame | GpuFrame | GambaranImage,
    bit_depth: int | None,
    method: int,
    radius: float,
    strength: float | None,
    iterations: int,
    mask: tuple[float, float],
) -> FilteredFrame | GpuFrame | GambaranImage: ...
