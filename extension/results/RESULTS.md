# Sharing calibration information for reliable explanations

## Scope and provenance

This is the extension branch of the project. All measurements in this package were generated in the recorded Colab environment. The official ReCalX Electricity CSV is pinned by commit and SHA-256. The supporting MLP uses the official demo architecture with batch size 256 and a corrected deep copy of the best validation checkpoint. This branch is not the separate paper-only isolated reproduction.

## Main measured comparison

Values below are Shrinkage minus ReCalX final-test NLL, after averaging severity levels and calibration draws within each trained seed. Negative is favorable. SD describes three training seeds, not a confidence interval. No checkpoint or alpha is selected on test performance.

            mean      std       min       max
budget                                       
50     -0.000503 0.000124 -0.000629 -0.000381
200    -0.000063 0.000134 -0.000195  0.000072
500    -0.000046 0.000045 -0.000075  0.000006

At 50 unique calibration labels, mean NLL is lower by 0.000503. Per-seed differences range from -0.000629 to -0.000381.

At 200 unique calibration labels, mean NLL is lower by 0.000063. Per-seed differences range from -0.000195 to 0.000072.

At 500 unique calibration labels, mean NLL is lower by 0.000046. Per-seed differences range from -0.000075 to 0.000006.

## Explanation fidelity

Below, positive differences mean the shrinkage ranking removed more predictive information under the remove-and-retrain proxy. This proxy is not proof of causal importance. Feature selection uses validation cases; final test cases are excluded from ranking and tuning.

                      mean      std
budget n_removed                   
50     2         -0.002321 0.004020
       3          0.000000 0.000000
500    2          0.000000 0.000000
       3          0.000000 0.000000

Budget 50, removing 2 features: shrinkage-minus-ReCalX loss increase -0.002321.

Budget 50, removing 3 features: shrinkage-minus-ReCalX loss increase 0.000000.

Budget 500, removing 2 features: shrinkage-minus-ReCalX loss increase 0.000000.

Budget 500, removing 3 features: shrinkage-minus-ReCalX loss increase 0.000000.

## Controlled calibration simulation

Eight bins have known population inverse temperatures. Each bin receives its own independent labeled observations; these n-per-bin budgets must not be confused with the shared unique-case budgets of the Electricity experiment. The similar regime has beta=0.6 in every bin; the different regime ranges geometrically from 0.25 to 3. Oracle excess NLL uses exact expected log-loss against known conditional probabilities. Error bars in these figures are approximate 95% intervals across independent simulated repetitions.

                                     excess_nll  beta_mse
regime    n_per_bin method                               
different 20        Fixed shrinkage    0.019694  0.398465
                    Pooled TS          0.058014  0.971835
                    ReCalX             0.053669 11.725407
                    Shrinkage CV       0.025285  1.388510
          50        Fixed shrinkage    0.014995  0.390890
                    Pooled TS          0.056408  0.985069
                    ReCalX             0.012944  0.296154
                    Shrinkage CV       0.012910  0.249033
          200       Fixed shrinkage    0.009865  0.356572
                    Pooled TS          0.055074  0.980507
                    ReCalX             0.002551  0.063915
                    Shrinkage CV       0.002643  0.065479
similar   20        Fixed shrinkage    0.017689  0.085593
                    Pooled TS          0.002946  0.012577
                    ReCalX             0.037544  0.274356
                    Shrinkage CV       0.005747  0.025898
          50        Fixed shrinkage    0.008096  0.036683
                    Pooled TS          0.001759  0.007763
                    ReCalX             0.012549  0.062651
                    Shrinkage CV       0.002204  0.009631
          200       Fixed shrinkage    0.001666  0.006937
                    Pooled TS          0.000204  0.000852
                    ReCalX             0.002368  0.009975
                    Shrinkage CV       0.000292  0.001209

## Protocol and statistical limits

Electricity has seven input features (the eighth CSV column is the label). Severity is the actual number of removed features, 0 through 7; this avoids duplicated severity labels created by rounding nominal 10% steps. Mean replacement uses training-only means. Three perturbation repeats share a parent label and never enter different CV folds. All five methods explain probabilities of the same original predicted class. Exact Shapley uses all 128 coalitions and 96 validation cases; its efficiency identity is checked numerically. The 2- and 3-feature deletion fractions are 28.57% and 42.86%, not exactly 20% and 40%.

The classifier uses random stratified train/validation/calibration/test pools of 60/10/15/15 percent, with train-only preprocessing. Thus this is not an evaluation of future-time deployment on an electricity stream. The tabular dataset is one empirical setting, with three training seeds and three calibration draws; broad superiority and statistical significance are not established. Calibration rank stability alone does not imply fidelity.

The histogram KL diagnostic differs from the consistent calibration estimator in the original paper and is not presented as an exact reproduction of that estimator. The positive inverse-temperature box [0.2,20] matches official temperature bounds [0.05,5]. Bounds, the severity protocol, target class and data split are explicit reproducibility choices.

## Selected regularization and resources

                count
selected_alpha       
0.01               16
0.1                 9
0.001               1
0.0                 1

{
  "execution": "Google Colab",
  "platform": "Linux-6.6.159+-x86_64-with-glibc2.39",
  "python": "3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]",
  "device": "cuda",
  "gpu": "Tesla T4",
  "packages": {
    "numpy": "2.4.6",
    "scipy": "1.16.3",
    "pandas": "2.2.3",
    "torch": "2.14.1+cu130",
    "scikit-learn": "1.6.1",
    "matplotlib": "3.10.0"
  },
  "config": {
    "seeds": [
      0,
      1,
      2
    ],
    "calibration_draws": 3,
    "budgets": [
      50,
      200,
      500
    ],
    "synthetic_repeats": 40,
    "maximum_epochs": 30,
    "shapley_cases": 96,
    "final_metric_cases": 3000
  },
  "source_sha256": {
    "synthetic.py": "dd9fa6a9b2072e16424a6200f8b3e3cb4aca77118053a179c53cd762c4cb6d55",
    "tabular.py": "1cb6f9c17083df671309fa1f2c29c793082333bc2c9c7ffa786dbeb3dcb4c9a7",
    "calibration.py": "5eac968f85bc3771b691b8b42138a887e59bde8a228eff3d2e424031a081b5a9",
    "run_experiments.py": "4b019ae45e7a39bfa3bb6a0c4657ae38be402d873b66f1776913ebc0f1bdf085",
    "report.py": "8d2fed8654b4505fb25ab6fc0fc226f2e10d4ff6daa57aa2a9d9fb0a27075863"
  },
  "elapsed_seconds": 116.57784485816956
}

## Theory and integration

See THEORY.md for convexity, stability, the bias-variance calculation, and the distinction between a fixed and an estimated pooled target. Use the cached logits and original-case IDs to integrate a teammate classifier without mixing calibration and test data. Do not describe this implementation as paper-only isolated work: it was designed with access to the official repository documentation.

## Sources

ReCalX paper: https://arxiv.org/abs/2511.10439

Official code and dataset: https://github.com/thomdeck/recalx/tree/222807cbcebb19603b3ae9150675a94ebc8b871b

![synthetic_excess_nll](figures/synthetic_excess_nll.png)

![synthetic_beta_mse](figures/synthetic_beta_mse.png)

![electricity_nll](figures/electricity_nll.png)

![electricity_severity](figures/electricity_severity.png)

![ranking_stability](figures/ranking_stability.png)

![remove_retrain](figures/remove_retrain.png)

![temperature_example](figures/temperature_example.png)