# ReCalX extension experiments

The extension studies when sharing perturbation-specific calibration information helps or hurts with limited labels. It uses positive inverse temperatures with quadratic shrinkage to a pooled target. The theoretical analysis, independent controlled simulation and one tabular support experiment form a focused response to the TA feedback.

## What is included

- calibration.py: convex calibration fits, original-case grouped cross-validation, metrics and mathematical consistency checks.
- synthetic.py: similar/different oracle-parameter regimes, independent repetitions, known population risk.
- tabular.py: pinned official Electricity data, a small MLP, disjoint splits, cached logits, exact Shapley values and matched remove-and-retrain evaluation.
- report.py: tables, figures and HTML/Markdown reports derived from actual saved measurements.
- THEORY.md: derivations and limitations, including the estimated-target term in stability and covariance in local risk.
- run_experiments.py: formal Colab execution entry point; it refuses formal training outside Colab.

This is the extension branch, not the team's separate author-code reproduction or the paper-only isolated branch. The implementation was developed with access to the official repository documentation and architecture.

## Colab execution

Use a T4 GPU when available. Upload the supplied source ZIP to the runtime, extract it, and run:

    python run_experiments.py --out results

Required packages are numpy, scipy, pandas, scikit-learn, matplotlib and torch; these are normally installed in Colab. No Drive mount or access to unrelated Drive files is needed. Results and checkpoints are saved after each stage. Rerunning uses completed checkpoint/cache files; downloaded result archives also contain the data, split IDs, actual environment versions and source checksums.

Formal experiment defaults: 40 independent repetitions per synthetic regime and budget; Electricity training seeds 0/1/2; 50/200/500 unique calibration cases; three stratified calibration draws; three mask repeats; 96 validation cases for exact explanations; 3000 final-test cases for metrics; maximum 30 MLP training epochs with validation early stopping.

Calibration fits, cross-validation and the analytical simulation run on Colab CPU. Classifier training and batched logit queries use the recorded Colab device. No specific GPU type, runtime or result is fabricated in advance.

## Important interpretation

The official temperature range T in [0.05,5] is matched by beta in [0.2,20]. On Electricity severity is the actual removed-feature count 0..7, giving eight distinct levels, rather than potentially duplicated nominal 10% labels. All methods explain the same original predicted class on the probability scale. Model-selection cases determine feature rankings; the final test set never selects features, alpha, or checkpoints.

The histogram KL diagnostic is not the paper's consistent KL calibration estimator. NLL and Brier are the primary probability scores; explanation fidelity requires its separate evaluation. All negative and mixed results are retained. Random stratified splitting does not establish temporal deployment performance.

## Integrating a teammate's reproduction

Replace the support classifier and split construction with the teammate's fixed checkpoint and original-case IDs, retaining train-only preprocessing. Cache arrays with explicit case, severity, repeat and class dimensions. The calibration API accepts bank shape (n_original_cases, n_levels, n_mask_repeats, n_classes), plus one label per original case. All methods must use identical cache entries.

For larger input dimensionality, exact coalition enumeration is infeasible; replace that module with a shared fixed set of sampled permutations and log the query budget. Do not infer removed features by comparing floating-point values to a baseline; preserve masks explicitly.

## Sources

Paper: https://arxiv.org/abs/2511.10439

Official code/data revision: https://github.com/thomdeck/recalx/tree/222807cbcebb19603b3ae9150675a94ebc8b871b
