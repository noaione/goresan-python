"""Classify decoded RGB or RGBA buffers using OGSOV and OGSOX."""

from __future__ import annotations

from ._goresan import (
    Model,
    OgsovPrediction,
    OgsoxPrediction,
    OgsoxV2Prediction,
    load_model,
)

__all__ = [
    "Model",
    "OgsovPrediction",
    "OgsoxPrediction",
    "OgsoxV2Prediction",
    "load_model",
]
