"""ReCalX: Core calibration module.

Implements temperature scaling, binned temperature scaling, and calibration metrics.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import optimize
from typing import Dict, Optional, Tuple


# =============================================================================
# Calibration Metrics
# =============================================================================

def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Apply softmax to logits."""
    logits = logits - logits.max(axis=axis, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum(axis=axis, keepdims=True)


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE).
    
    Args:
        probs: Predicted probabilities (n_samples, n_classes)
        labels: True labels (n_samples,)
        n_bins: Number of bins
        
    Returns:
        ECE value in [0, 1]
    """
    predictions = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    
    bins = np.linspace(0, 1, n_bins + 1)
    ece_value = 0.0
    
    for i in range(n_bins):
        in_bin = (confidences >= bins[i]) & (confidences < bins[i + 1])
        prop_in_bin = np.mean(in_bin)
        
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece_value += np.abs(conf_in_bin - acc_in_bin) * prop_in_bin
    
    return float(ece_value)


def ece_kl(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """KL-divergence based Expected Calibration Error.
    
    Measures calibration error as KL divergence between predicted
    and empirical distributions within bins.
    """
    predictions = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    
    bins = np.linspace(0, 1, n_bins + 1)
    ece_kl_value = 0.0
    
    for i in range(n_bins):
        in_bin = (confidences > bins[i]) & (confidences <= bins[i + 1])
        
        if np.sum(in_bin) > 0:
            empirical_acc = np.mean(accuracies[in_bin])
            empirical_dist = np.array([1 - empirical_acc, empirical_acc])
            empirical_dist = np.clip(empirical_dist, 1e-45, None)
            
            for conf in confidences[in_bin]:
                pred_dist = np.array([1 - conf, conf])
                pred_dist = np.clip(pred_dist, 1e-45, None)
                ece_kl_value += np.sum(empirical_dist * np.log(empirical_dist / pred_dist))
    
    return float(ece_kl_value / len(probs))


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Brier score (mean squared error of probabilities)."""
    n_classes = probs.shape[1]
    labels_onehot = np.eye(n_classes)[labels]
    return float(np.mean(np.sum((probs - labels_onehot) ** 2, axis=1)))


# =============================================================================
# Temperature Scaling
# =============================================================================

def _cross_entropy_loss(temperature: float, logits: np.ndarray, labels_onehot: np.ndarray) -> float:
    """Cross-entropy loss with temperature scaling."""
    n = np.sum(np.exp(logits / temperature), axis=1)
    p = np.clip(np.exp(logits / temperature) / n[:, None], 1e-20, 1 - 1e-20)
    N = p.shape[0]
    return -np.sum(labels_onehot * np.log(p)) / N


def temperature_scaling(
    logits: np.ndarray,
    labels: np.ndarray,
    bounds: Tuple[float, float] = (0.05, 5.0)
) -> float:
    """Learn optimal temperature via cross-entropy minimization.
    
    Args:
        logits: Model logits (n_samples, n_classes)
        labels: True labels (n_samples,)
        bounds: Search bounds for temperature
        
    Returns:
        Optimal temperature
    """
    n_classes = logits.shape[1]
    labels_onehot = np.eye(n_classes)[labels]
    
    result = optimize.minimize(
        _cross_entropy_loss,
        x0=1.0,
        args=(logits, labels_onehot),
        method='L-BFGS-B',
        bounds=[bounds],
        options={'ftol': 1e-12}
    )
    
    return float(result.x[0])


def learn_binned_temperatures(
    logits_by_strength: Dict[float, np.ndarray],
    labels: np.ndarray,
    perturbation_strengths: Optional[list] = None,
    cal_size: int = 1000
) -> np.ndarray:
    """Learn temperature for each perturbation bin.
    
    Args:
        logits_by_strength: Dict {perturbation_strength: logits}
            If logits are concatenated across repeats, labels are tiled accordingly.
        labels: True labels (for a single repeat)
        perturbation_strengths: List of strengths [0.0, 0.1, ..., 0.9]
        cal_size: Number of samples to use for calibration
    """
    if perturbation_strengths is None:
        perturbation_strengths = [round(i * 0.1, 1) for i in range(10)]
    
    temperatures = []

    for strength in perturbation_strengths:
        if strength not in logits_by_strength:
            temperatures.append(1.0)
            continue

        logits = logits_by_strength[strength]

        # If logits are concatenated across repeats, tile labels to match
        n_repeats = len(logits) // len(labels)
        expanded_labels = np.tile(labels, n_repeats) if n_repeats > 1 else labels

        # Use calibration subset
        cs = min(cal_size, len(logits))
        temp = temperature_scaling(logits[:cs], expanded_labels[:cs])
        temperatures.append(temp)

    return np.array(temperatures, dtype=np.float32)


# =============================================================================
# Binned Temperature Scaling Model Wrapper
# =============================================================================

class BinnedTemperatureScaling(nn.Module):
    """ReCalX: Adaptive temperature scaling for perturbation-based explanations.
    
    Wraps a base model and applies bin-specific temperature scaling based on
    the inferred perturbation level of each input.
    
    Args:
        model: Base classification model
        temperatures: Learned temperatures per perturbation bin
        num_bins: Number of perturbation bins (default: 10)
    """
    
    def __init__(
        self,
        model: nn.Module,
        temperatures: np.ndarray,
        num_bins: int = 10
    ):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(
            torch.tensor(temperatures, dtype=torch.float32),
            requires_grad=False
        )
        self.num_bins = num_bins
        self.unperturbed_input: Optional[torch.Tensor] = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with adaptive temperature scaling."""
        logits = self.model(x)
        
        # Infer perturbation levels
        with torch.no_grad():
            perturb_levels = torch.tensor(
                [self._infer_perturbation_level(x[i]) for i in range(len(x))],
                device=logits.device
            )
        
        # Apply temperature scaling
        bin_indices = (perturb_levels * self.num_bins).long().clamp(0, self.num_bins - 1)
        temps = self.temperature.to(logits.device)[bin_indices].reshape(-1, 1)
        
        return logits / temps
    
    def _infer_perturbation_level(self, x: torch.Tensor) -> float:
        """Infer perturbation level by comparing to unperturbed reference."""
        if self.unperturbed_input is None:
            return 0.0
        
        # Fraction of features that differ from original
        diff = (x != self.unperturbed_input).float()
        level = float(diff.mean().item())
        return round(level, 1)
    
    def set_unperturbed_input(self, x: torch.Tensor):
        """Set reference input for perturbation inference."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        self.unperturbed_input = x[0].detach()
    
    def calibrate_logits(self, logits: torch.Tensor, perturbation_level: float) -> torch.Tensor:
        """Apply calibration to precomputed logits at a given perturbation level."""
        bin_idx = min(int(perturbation_level * self.num_bins), self.num_bins - 1)
        temp = self.temperature[bin_idx]
        return logits / temp
