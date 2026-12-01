"""ReCalX: Recalibration for Perturbation-Based Explanations.

A minimal implementation for learning adaptive temperature scaling
to improve calibration during feature perturbation-based explanations.
"""

from .calibration import (
    temperature_scaling,
    learn_binned_temperatures,
    BinnedTemperatureScaling,
    ece,
    ece_kl,
    brier_score,
)

__all__ = [
    "temperature_scaling",
    "learn_binned_temperatures", 
    "BinnedTemperatureScaling",
    "ece",
    "ece_kl",
    "brier_score",
]
