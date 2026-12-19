import sys
from io import BytesIO
from pickle import dumps, loads  # ruff: ignore[suspicious-pickle-import]
from types import MappingProxyType, ModuleType

import numpy as np
import pytest

from goresan import spreads


def test_feature_cache_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    features = spreads.edge_features(np.full((36, 17), 240, dtype=np.uint8))
    restored = loads(dumps(features))  # ruff: ignore[suspicious-pickle-usage]
    assert restored.__getnewargs__() == features.__getnewargs__()

    # Caches written by mangaspreads and by genga-panel 0.0.1, which predate the panel-border flags.
    for package_name, native_name in (("mangaspreads", "_mangaspreads"), ("genga_panel", "spreads")):
        package = ModuleType(package_name)
        native = ModuleType(f"{package_name}.{native_name}")

        class EdgeFeatures:
            def __getnewargs__(self):
                return features.__getnewargs__()[:5]

        EdgeFeatures.__module__ = native.__name__
        EdgeFeatures.__qualname__ = "EdgeFeatures"
        with monkeypatch.context() as patch:
            patch.setattr(native, "EdgeFeatures", EdgeFeatures, raising=False)
            patch.setattr(package, native_name, native, raising=False)
            patch.setitem(sys.modules, package.__name__, package)
            patch.setitem(sys.modules, native.__name__, native)
            cache = dumps({12: EdgeFeatures(), 13: None})

        loaded = spreads.load_features(BytesIO(cache))
        assert isinstance(loaded, dict)
        assert isinstance(loaded[12], spreads.EdgeFeatures)
        assert loaded[12].left == features.left
        assert not loaded[12].left_has_panel_border and not loaded[12].right_has_panel_border
        assert loaded[13] is None


def test_mappings_and_maximum_page_number():
    last = (1 << 64) - 1
    pages = MappingProxyType({last: np.full((36, 17), 240, dtype=np.uint8)})
    features = MappingProxyType(spreads.compute_features(pages, threads=1))
    assert list(features) == [last]
    assert spreads.detect_from_features(features) == []
    assert spreads.detect_spreads(pages) == []
    with pytest.raises(ValueError, match="consecutive"):
        spreads.detect_from_features(features, pairs=[(last, last)])
