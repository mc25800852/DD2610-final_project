Earlier standalone author-code reproduction

Upstream code, data and notebooks are unchanged in author_code/ (see AUTHOR_SOURCE_MANIFEST.json and the original LICENCE). runner/ executes the notebook and writes separate implementation checks. REFERENCE_NUMBERS.json is an input to result summarization; it records upstream stored outputs, not this run's measurements. PROTOCOL.txt documents the execution.

Final newly executed notebook, measurements, audit, figures and environment are in results/. Author-stored notebook outputs in author_code/ are upstream source material; use results/demo_tabular_executed.ipynb for our actual run.

From the repository root in Colab:
cp -R reproduction /content/reproduction_run
python /content/reproduction_run/runner/reproduce.py

This historical run is retained as code and completed results. The project-level reproduction reference is now the teammates' independent/recalx and recalx-reproduce branches. It is not a matched baseline for our shrinkage experiment.
