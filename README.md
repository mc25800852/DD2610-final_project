# ReCalX final project experiments

This branch contains the completed **inverse-temperature shrinkage extension**, the follow-up **calibration-sample stability study**, and a separate **replication and audit of the released Electricity demo**. It also includes English reports, LaTeX sources, a Chinese learning guide, recorded measurements and the actual model/logit artifacts.

## Start here

- [Integrated extension report (6 pages)](reports/extension/Extension_Integrated_Report.pdf)
- [Chinese summary and oral-exam learning guide (4 pages)](reports/extension/Extension_Learning_Guide_CN.pdf)
- [Official-code reproduction and audit (3 pages)](reproduction/Reproduction_Report.pdf)
- [Direct stability addendum (3 pages)](stability/Stability_Addendum.pdf)

## Research question and measured findings

ReCalX fits separate temperatures at different masking severities. With few original calibration labels, those estimates may be noisy. Our extension shrinks positive inverse temperatures toward a pooled target and studies the resulting bias, variance and explanation sensitivity.

- **Controlled simulation:** sharing helps similar bins; excessive pooling introduces bias when their true parameters differ.
- **Electricity:** with 50 calibration cases, mean NLL changes from **0.599310** for independent ReCalX to **0.598807** for CV shrinkage (about **0.084%** relative improvement). Ranking stability and remove/retrain fidelity do not improve.
- **Direct sensitivity:** for one-original-case replacement at n=50 and fixed lambda=1, mean Shapley RMS changes from **0.002814** to **0.000768** with a fixed target, versus **0.002719** with a re-estimated target. The fixed target consumes 500 extra anchor labels and is a mechanistic control, not an equal-label-budget performance claim.
- **Author-code replication:** the released Electricity notebook executes successfully, reproducing a calibration-improvement trend. Its two sampled importance rankings are identical in this run, so no additional remove/retrain fidelity benefit appears. Separate audits document parent-sample overlap, reference-input/bin inference issues, shallow checkpoint copying and metric/protocol differences. The audits do not isolate the causal contribution of each issue.

Only one real dataset and three extension training seeds were studied. The conditional theorem assumes fixed positive regularization and does not automatically cover CV selection. Improved numerical stability does not establish faithful or causal explanations. The reproduction is an author-code run, not a paper-only isolated reconstruction or an exact replication of all paper tables.

## Repository structure

| Directory | Contents |
| --- | --- |
| `extension/` | Shrinkage estimator, simulation, Electricity experiment, theory and original measured outputs. |
| `stability/` | Fixed-lambda neighboring-case and whole-subset resampling experiments, cached inputs, sample plans, raw parameters and results. |
| `reproduction/` | Pinned unmodified author repository, execution harness, freshly executed notebook, checkpoint, metrics and separate implementation audits. |
| `reports/extension/` | Integrated report, editable LaTeX, Chinese PDF/text guide, figures and selected evidence tables. |

Large duplicate delivery ZIPs, local environments, authentication launchers, access tokens and unrelated course materials are excluded. Individual experiment-result manifests are retained unchanged; `UPLOAD_MANIFEST.json` records the files assembled for this branch.

## Running in Google Colab

Formal experiment entry points intentionally require Colab. Install dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Run the original extension in a Colab T4 environment:

```bash
python extension/run_experiments.py --out artifacts/extension
```

Run the direct stability study on cached logits (CPU is sufficient):

```bash
python stability/source/stability.py --inputs stability/inputs --out artifacts/stability/results --repeats 40
```

To rerun the released author notebook, copy the reproduction directory to a fresh Colab working directory so the committed measurement snapshot remains intact:

```bash
cp -R reproduction /content/reproduction_run
python /content/reproduction_run/runner/reproduce.py
```

The harness executes the author notebook cells unchanged and saves new outputs; audits and the paper-style calibration check are explicitly separate. Read [the reproduction notes](reproduction/README.txt) before interpreting its metrics.

The original environments and package versions are recorded in each `results/environment.json`. The upstream requirements have lower bounds, so a newer environment is not guaranteed to produce bitwise-identical measurements. Local correctness checks and report compilation are distinct from the formal Colab runs. `artifacts/` is ignored to prevent accidental replacement of the committed result snapshots.

## Integrity, data and attribution

Each `results/SHA256SUMS.json` verifies the original Colab-generated outputs relative to its own results directory. Case IDs, splits, temperatures, source hashes and validation checks are included. Reporting summaries do not replace the raw experiments.

Electricity data and the vendored author implementation come from revision [`222807cbcebb19603b3ae9150675a94ebc8b871b`](https://github.com/thomdeck/recalx/tree/222807cbcebb19603b3ae9150675a94ebc8b871b). The original licence is preserved at [reproduction/author_code/LICENCE](reproduction/author_code/LICENCE). Vendored code and author-stored notebook outputs are distinguished from this project's new execution and extension. Consultation of the author repository is recorded in the reports.

References:

- Decker, Tresp and Buettner, *Improving Perturbation-based Explanations by Understanding the Role of Uncertainty Calibration*, NeurIPS 2025: https://arxiv.org/abs/2511.10439
- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017: https://proceedings.mlr.press/v70/guo17a.html
