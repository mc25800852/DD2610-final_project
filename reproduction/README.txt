ReCalX official-code reproduction and implementation audit

This branch runs the pinned public Electricity demo, with author code-cell sources and library files unchanged. It is separate from the shrinkage extension and is NOT an isolated reimplementation based only on the paper. A successful demo run must not be relabelled an exact reproduction of all paper figures/tables.

Read Reproduction_Report.pdf and the measured results/RESULTS.txt. The original notebook's stored outputs and the new execution outputs are kept separately.

Files:
- author_code/: byte-for-byte official repository at revision 222807cbcebb19603b3ae9150675a94ebc8b871b, with original MIT licence.
- AUTHOR_SOURCE_MANIFEST.json: repository revision, download checksum and file hashes.
- AUTHOR_STORED_OUTPUTS.txt / REFERENCE_NUMBERS.json: rounded observations saved in the author's notebook; environment unspecified.
- runner/: execution harness and reporting code; audit changes are explicit and separate from official execution.
- PROTOCOL.txt: official execution and additional checks fixed before observing the new results.
- results/demo_tabular_executed.ipynb: fresh execution of every official code cell; embedded figures and actual stdout/stderr.
- results/author_base_model.pt: actually trained base classifier, not an author-provided pretrained model.
- results/author_calibration_metrics.csv / author_remove_retrain.csv: original-demo outputs.
- results/author_feature_rankings.json: actual sampled Shapley importance and ranks.
- results/implementation_audit.json: original-case evaluation overlap, wrong-reference inference, bin mapping and shallow-copy aliasing.
- results/audit_disjoint_parent_cases.csv: same classifier and temperatures, excluding all mask repeats of calibration parents; remaining cases still participated in early stopping.
- results/paper_style_calibration_check.csv: explicitly changed calibration/evaluation protocol, 200 parents x10 repeats and 5000 independent test parents. The classifier remains the demo-trained one; metric is still the official histogram diagnostic, not the paper's consistent KL estimator.
- results/author_case_ids.npz / paper_style_case_ids.npz: original IDs for checking splits and parent disjointness.
- results/author_evaluation_cache.npz: saved logits/labels from the executed demo for verification.
- results/environment.json / cell_timings.json: actual Colab device, package versions and elapsed stage times.
- results/SHA256SUMS.json: original Colab-generated result manifest.

Important interpretation:
The demo's 1000-prefix row removal is not parent-level isolation across mask repeats. Its explanation wrapper compares a batch against one first-case reference, and its raw-logit callable differs from the paper's probability function. Its shallow checkpoint copy does not clone tensor storage. The source also computes uncalibrated and recalibrated sampled Shapley values in successive calls without explicitly matching their random permutations, so ranking differences cannot automatically be attributed only to calibration. None of these issues is silently patched in the as-is run.

The released demo uses 500 explanation cases and retraining seed [0], unlike the paper text's 1000 explanation cases and three retraining seeds. Negative or differing fidelity outcomes are retained. The final report distinguishes runnable-code replication, reference-output comparison and fidelity of the public implementation to the paper's described method.

To rerun, copy the complete source package to a fresh Colab T4 environment, install author_code/requirements.txt, and run python runner/reproduce.py from the package root. The harness writes results/ and refuses formal execution outside Colab. Use a fresh project copy to preserve the downloaded results. No credentials or CLI session tokens are included. No Canvas submission or external message has been made.
