"""ReCalX wrapper for ImageNet models.

Simple wrapper to apply binned temperature scaling to pretrained ImageNet classifiers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from typing import Optional
from torchvision import models


class ReCalXImageModel(nn.Module):
    """Wraps an ImageNet model with ReCalX calibration.
    
    Loads precomputed temperatures from a CSV file and applies
    appropriate temperature scaling based on inferred perturbation level.
    
    Args:
        base_model: Base ImageNet classifier (e.g., DenseNet121)
        temperatures_csv: Path to CSV with 'perturbation_level' and 'temperature' columns
        device: Device to run on
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        temperatures_csv: str,
        device: str = 'cuda'
    ):
        super().__init__()
        
        self.model = base_model.to(device)
        self.model.eval()
        self.device = device
        
        # Load temperatures from CSV
        temps_df = pd.read_csv(temperatures_csv)
        self.temperature = torch.tensor(
            temps_df['temperature'].values, 
            dtype=torch.float32
        ).to(device)
        self.num_bins = len(self.temperature)
        
        # Reference for perturbation inference
        self.unperturbed_input: Optional[torch.Tensor] = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward with adaptive temperature scaling. Returns log-softmax."""
        x = x.to(self.device)
        
        with torch.no_grad():
            logits = self.model(x)
        
        # Infer perturbation level per sample
        perturb_levels = torch.tensor(
            [self._infer_perturbation_level(x[i]) for i in range(len(x))],
            device=self.device
        )
        
        # Apply temperature scaling
        bin_indices = (perturb_levels * self.num_bins).long().clamp(0, self.num_bins - 1)
        temps = self.temperature[bin_indices].reshape(-1, 1)
        scaled_logits = logits / temps
        
        return torch.log(F.softmax(scaled_logits, dim=1) + 1e-8)
    
    def _infer_perturbation_level(self, x: torch.Tensor) -> float:
        """Infer perturbation by comparing to unperturbed reference."""
        if self.unperturbed_input is None:
            return 0.0
        
        diff = (x != self.unperturbed_input).float()
        level = diff.mean(axis=(0, 1, 2)).round(decimals=1).item()
        return level
    
    def set_unperturbed_input(self, x: torch.Tensor):
        """Set reference image for perturbation inference."""
        if x.dim() == 3:
            x = x.unsqueeze(0)
        self.unperturbed_input = x[0].to(self.device).detach()
    
    def get_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Get calibrated probabilities."""
        return torch.exp(self.forward(x))

    def set_baseline(self, x: torch.Tensor):
        """Set baseline for perturbation (e.g., zeros)."""
        self.baseline = x.to(self.device)


class ModelWithSoftmax(nn.Module):
    """Wraps a model to output log-softmax (matching calibrated model output)."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        logits = self.model(x)
        return torch.log(F.softmax(logits, dim=1) + 1e-8)


def load_densenet_recalx(temperatures_csv: str, device: str = 'cuda') -> ReCalXImageModel:
    """Load DenseNet121 with ReCalX calibration.
    
    Args:
        temperatures_csv: Path to temperatures CSV file
        device: Device to use
        
    Returns:
        ReCalX-wrapped DenseNet121 model
    """
    base_model = models.densenet121(weights='DEFAULT')
    return ReCalXImageModel(base_model, temperatures_csv, device)
