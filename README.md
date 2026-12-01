# ReCalX: Recalibration for Perturbation-Based Explanations

Accompanying code for [Improving Perturbation-based Explanations by Understanding the Role of Uncertainty Calibration](https://arxiv.org/abs/2511.10439) (NeurIPS 2025).

![ReCalX Overview](data/recalX_overview.png)

Perturbation-based explanation methods typically query the model on modified inputs and aggregate the resulting prediction changes to identify relevant features. However, we show that models typically produce significantly miscalibrated output probabilities under commonly used perturbations. This means that the underlying predictions used to derive explanations do not reflect actual changes in class likelihoods, obscuring true feature importance. To mitigate this, we propose ReCalX as a simple recalibration technique that enables reliable outputs under explainability-specific perturbations, leading to more informative explanation results.

## Setup

```bash
pip install -r requirements.txt
```

## Quick Start

### Tabular Data

```python
from recalx import learn_binned_temperatures, BinnedTemperatureScaling
from recalx.perturbations import compute_perturbed_logits

# 1. Precompute logits under different perturbation levels
logits_by_strength = compute_perturbed_logits(
    model=model, data=X_val, labels=y_val,
    feature_means=X_train.mean(axis=0),
    perturbation_strengths=[0.0, 0.1, 0.2, ..., 0.9]
)

# 2. Learn binned temperatures
temperatures = learn_binned_temperatures(logits_by_strength, y_val)

# 3. Wrap model for calibrated explanations
calibrated_model = BinnedTemperatureScaling(model, temperatures)
calibrated_model.set_unperturbed_input(x_to_explain)

# 4. Use with any perturbation-based explanation method
from captum.attr import ShapleyValueSampling
explainer = ShapleyValueSampling(calibrated_model)
attributions = explainer.attribute(x_to_explain, baselines=baseline)
```

### Image Models

```python
from recalx.image_wrapper import load_densenet_recalx

model = load_densenet_recalx('data/densenet_temperatures.csv')
model.set_unperturbed_input(image_tensor)

explainer = Lime(model)
attributions = explainer.attribute(image_tensor, target=target_class, ...)
```

## Project Structure

```
recalx_clean/
├── recalx/
│   ├── __init__.py          # Main exports
│   ├── calibration.py       # Temperature scaling and calibration metrics
│   ├── perturbations.py     # Feature perturbation utilities
│   ├── model.py             # Simple MLP for tabular demos
│   └── image_wrapper.py     # ImageNet model wrapper
├── data/                    # Demo data and precomputed temperatures
├── demo_tabular.ipynb       # Tabular demo (Electricity dataset)
├── demo_images.ipynb        # Image demo (DenseNet121 on ImageNet)
└── requirements.txt
```

## Demos

- **demo_tabular.ipynb** -- Train an MLP, learn ReCalX temperatures, compare calibration errors across perturbation levels, and validate explanation quality via remove-and-retrain.
- **demo_images.ipynb** -- Load a pretrained DenseNet121 with ReCalX, visualize confidence under perturbation, and compare Shapley explanations.

### Reproducing the Demo Figures

Run all cells in either notebook from the repository root. Generated figures are saved as 300-DPI PNG files in `figures/`:

- `demo_tabular.ipynb`: learned temperatures, calibration errors, and Electricity remove-and-retrain results.
- `demo_images.ipynb`: the sample image, perturbation masks, single-image confidence under perturbation, superpixels, and Shapley comparison.

These are demo-scale reproductions, not the complete paper experiments: this repository only includes the Electricity dataset and one example image. In particular, the image confidence chart is an illustration for one image, not a calibration metric; the paper's aggregate calibration and multi-dataset results require additional datasets, validation predictions, and model outputs.

## Citation

```bibtex
@inproceedings{
  decker2025improving,
  title={Improving Perturbation-based Explanations by Understanding the Role of Uncertainty Calibration},
  author={Thomas Decker and Volker Tresp and Florian Buettner},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year={2025},
  url={https://openreview.net/forum?id=AjOl3iahHd}
}
```
