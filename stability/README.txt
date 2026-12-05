Fixed-lambda calibration-sample stability experiment

Code: source/stability.py, source/calibration.py, source/stability_report.py.
Required frozen calibration/explanation inputs: inputs/ (no final-test arrays).
Design: PROTOCOL.txt. Final measurements, figures, case plans, validation and environment: results/.

From the repository root in Colab:
python stability/source/stability.py --inputs stability/inputs --out artifacts/stability/results --repeats 40

The final report is reports/extension/Extension_Integrated_Report.pdf.
At n=50 and lambda=1, a fixed target reduces Shapley RMS about 73%; a refit target about 3%. The fixed target uses 500 additional labels, so it is a conditional mechanism control. There is no claim of improved fidelity or an equal-budget 73% practical gain.
