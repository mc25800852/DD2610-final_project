ReCalX extension: integrated report and study guide

Recommended reading order:
1. Extension_Learning_Guide_CN.pdf (4 pages): Chinese summary, temperature/Shapley worked examples, theory boundaries, measured results, 10 oral questions and learning sequence.
2. Extension_Integrated_Report.pdf (6 pages): coherent English technical report covering the estimator, conditional theory, controlled simulation, Electricity evidence and the added direct numerical stability experiments.

Editable materials:
- Extension_Integrated_Report.tex: English LaTeX source. Compile from this directory so figures/ resolves.
- Extension_Learning_Guide_CN.txt: Chinese text for copying/editing; the PDF contains the formatted tables.
- figures/: plots copied from completed experiment outputs.
- evidence/: saved measurements, summaries and actual environment records used for the report. These are reporting inputs, not an additional experiment or new training run.
- REPORT_SOURCE_MANIFEST.json / PACKAGE_SHA256.json: provenance and integrity records.

Interpretation:
The extension has a small observed probability-score gain and no fidelity gain on one real dataset. Strong fixed-target sensitivity reduction is a mechanistic control that consumes 500 extra anchor labels, not an equal-budget practical performance improvement. The fixed-positive-lambda theorem does not automatically cover CV selection. The author-code reproduction is separate and its implementation findings are not credited as extension results or mixed numerically into this report.

The full code, original sampled-case plans, cached logits and model checkpoints remain in the previously supplied ReCalX_Extension and ReCalX_Stability experiment packages. This reporting package is intended for understanding, editing and presentation preparation; it does not duplicate those full experiment archives. No results were changed or retuned during report production. No submission or external message was made.
