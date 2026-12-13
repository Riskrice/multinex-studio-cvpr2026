"""Multinex Studio — Engineering-grade implementation of Multinex (CVPR 2026)."""

from multinex_studio.core.multinex import (
    ForwardTrace,
    Multinex,
    MultinexNano,
    build_model_from_config,
)
from multinex_studio.core.priors import ChrominanceExtractor, IlluminationExtractor

__all__ = [
    "ChrominanceExtractor",
    "ForwardTrace",
    "IlluminationExtractor",
    "Multinex",
    "MultinexNano",
    "build_model_from_config",
]
__version__ = "1.0.0"
