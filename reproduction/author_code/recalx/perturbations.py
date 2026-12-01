"""Perturbation functions for ReCalX.

Implements mean-replacement perturbation strategy used in the paper.
"""

import numpy as np
from typing import Dict, Optional


def perturb_features(
    data: np.ndarray,
    strength: float,
    feature_means: np.ndarray,
    random_state: Optional[int] = None
) -> np.ndarray:
    """Perturb features by replacing fraction with mean values.
    
    Args:
        data: Data array (n_samples, n_features)
        strength: Fraction of features to perturb [0.0, 1.0]
        feature_means: Mean value per feature from training set
        random_state: Random seed for reproducibility
        
    Returns:
        Perturbed data with selected features replaced by means
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples, n_features = data.shape
    n_perturb = int(strength * n_features)
    
    if n_perturb == 0:
        return data.copy()
    
    perturbed = data.copy()
    
    for i in range(n_samples):
        idx = np.random.choice(n_features, n_perturb, replace=False)
        perturbed[i, idx] = feature_means[idx]
    
    return perturbed


def compute_perturbed_logits(
    model,
    data: np.ndarray,
    labels: np.ndarray,
    feature_means: np.ndarray,
    perturbation_strengths: Optional[list] = None,
    n_repeats: int = 5,
    device: str = 'cpu'
) -> Dict[float, np.ndarray]:
    """Compute logits for multiple perturbation strengths.
    
    Args:
        model: PyTorch model
        data: Input data (n_samples, n_features)
        labels: True labels
        feature_means: Training set feature means
        perturbation_strengths: List of strengths [0.0, 0.1, ..., 0.9]
        n_repeats: Number of random perturbations to concatenate
        device: Device for inference
        
    Returns:
        Dict mapping strength -> concatenated logits
    """
    import torch
    
    if perturbation_strengths is None:
        perturbation_strengths = [round(i * 0.1, 1) for i in range(10)]
    
    model.eval()
    logits_by_strength = {}
    
    for strength in perturbation_strengths:
        all_logits = []
        
        for seed in range(n_repeats):
            perturbed = perturb_features(data, strength, feature_means, seed)
            
            with torch.no_grad():
                x = torch.tensor(perturbed, dtype=torch.float32).to(device)
                logits = model(x).cpu().numpy()
            
            all_logits.append(logits)
        
        # Concatenate across perturbation seeds
        logits_by_strength[strength] = np.concatenate(all_logits, axis=0)
    
    return logits_by_strength
