ReCalX: fixed-lambda calibration-sample stability addendum

Start with Stability_Addendum.pdf (3 pages), or Extension_Report_With_Stability.pdf (previous 4-page report plus this addendum). Stability_Addendum.tex is editable and refers to the figures under results/. Original extension outputs and their checksum manifest were not modified.

Formal experiment ran in Google Colab CPU. The frozen original models' saved calibration and validation logits are sufficient; no GPU, classifier retraining, fresh masks or final-test arrays are needed. Forty repeated pairs at each budget (50,200,500), three classifiers, seven fixed strengths and two target modes yield 10,080 pair measurements. The 500-label fixed anchor is disjoint from all evaluated calibration subsets. It is an additional-label control for testing the conditional theory, not a fair same-budget predictive competitor.

Reading the findings:
- A one-original-case replacement tests the neighboring-data mechanism. Whole-subset resampling is a separate empirical stress test.
- With a fixed target, lambda=1 reduces n=50 one-replacement mean Shapley RMS from .002814 to .000768 (about 73%). With a target re-estimated on every subset it is .002719 (about 3% lower). Weak shrinkage can worsen numerical Shapley stability.
- Stronger shrinkage does not remove uncertainty in a target estimated from the same small calibration sample. Complete pooling with a fixed target has zero variation by construction and says nothing about fidelity.
- All 4,320 eligible rows satisfy both conditional bounds. They are conservative finite-logit-pool bounds; empirical satisfaction is not proof of tightness, future-input validity, stability after CV selection, or explanation quality.
- Mean changes are first averaged within each training seed, then over three seeds. Error bars are descriptive seed SD. Repeated subsets overlap and condition on the same empirical pool.

Files:
PROTOCOL.txt: design fixed before seeing these new outputs.
source/: experiment and reporting code, including the original scalar calibration solver.
inputs/: calibration/validation arrays only, plus original-file checksums. No test arrays or labels.
results/pair_metrics.csv: pairwise RMS/maximum numerical changes, target drift, bounds and controls.
results/fitted_parameters.csv: all fitted beta and T values per severity and sampled dataset.
results/severity_changes.csv: per-severity absolute beta and T changes.
results/case_plan_seed*.npz: original-case IDs, anchor IDs, replacement positions and explained IDs.
results/metrics_per_training_seed.csv: mean repetitions within each trained seed.
results/ratios_vs_unregularized_per_seed.csv: ratios of within-seed mean sensitivities.
results/pair_max_p95_within_seed.csv: within-seed 95th percentiles of pairwise maxima (not confidence bounds).
results/figures/: all four plots.
results/environment.json: recorded Colab versions, source/input hashes and measured runtime.
results/SHA256SUMS.json: unchanged 25-file manifest produced in Colab and verified after download.
post_download_validation.json: additional local integrity and transformation checks; no formal training run locally.

To reproduce in a Colab environment, extract this package and run from its root:
  python source/stability.py --inputs inputs --out new_run/results --repeats 40
This preserves the downloaded original results. Required packages: numpy, scipy, pandas, matplotlib, scikit-learn. Actual measured versions are in environment.json. The script refuses a formal run outside Colab. No credentials or CLI session tokens are included. Authorizations remain in the native macOS keychain.

Bounds are intentionally absent for lambda=0 and independent-subset comparisons. Bound-tightness ratios are also undefined for exactly-zero fixed-target full-pooling bounds; these CSV nulls are intentional, not missing measured stability values.
