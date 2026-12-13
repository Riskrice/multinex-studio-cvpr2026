"""Classical Image Processing Baselines for Comparative Evaluation."""

from multinex_studio.baselines.classical import (
    CLASSICAL_BASELINES,
    enhance_clahe,
    enhance_gamma,
    enhance_lime,
    enhance_msrcr,
    run_baseline,
)

__all__ = [
    "CLASSICAL_BASELINES",
    "enhance_clahe",
    "enhance_gamma",
    "enhance_lime",
    "enhance_msrcr",
    "run_baseline",
]
