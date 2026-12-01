"""Describe actual author-code execution separately from audits and protocol checks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def make_report(out,root):
    out=Path(out);a=json.loads((out/'author_results.json').read_text());audit=json.loads((out/'implementation_audit.json').read_text())
    env=json.loads((out/'environment.json').read_text());ref=json.loads((root/'REFERENCE_NUMBERS.json').read_text())
    base=pd.read_csv(out/'author_calibration_metrics.csv');dis=pd.read_csv(out/'audit_disjoint_parent_cases.csv');ps=pd.read_csv(out/'paper_style_calibration_check.csv');roar=pd.read_csv(out/'author_remove_retrain.csv')
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors={'Uncalibrated':'#777777','Standard TS':'#cc8844','ReCalX':'#228866'}
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for ax,data,title in zip(axes,[base,dis,ps],['Official notebook as released','Same fit, disjoint parent cases','200 x 10 calibration; 5000 test cases']):
        for method,group in data.groupby('method',sort=False):ax.plot(group.strength,group.ECE_KL,marker='o',label=method,color=colors[method])
        ax.set(title=title,xlabel='Nominal perturbation strength',ylabel='Official histogram ECE_KL')
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(figdir/'calibration_protocols.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for ax,metric,title in zip(axes,['test_accuracy','relative_nll_increase'],['Test accuracy','Relative NLL increase after retraining']):
        for method,g in roar.groupby('method',sort=False):ax.plot(g.n_removed,g[metric],marker='o',label=method,color=colors[method])
        ax.set(title=title,xlabel='Top-ranked features removed',ylabel=metric)
    axes[0].legend();fig.tight_layout();fig.savefig(figdir/'official_remove_retrain.png',dpi=160);plt.close(fig)
    summaries=[]
    for name,data in [('official_as_is',base),('disjoint_parent_audit',dis),('paper_style_calibration_check',ps)]:
        for method,g in data.groupby('method',sort=False):
            summaries.append(dict(protocol=name,method=method,mean_histogram_kl=float(g.ECE_KL.mean()),max_histogram_kl=float(g.ECE_KL.max()),mean_ece=float(g.ECE.mean()),mean_brier=float(g.Brier.mean())))
    pd.DataFrame(summaries).to_csv(out/'protocol_summary.csv',index=False)
    aggregate=dict(actual=a,author_stored_reference=ref,audit=audit,protocol_summary=summaries,
                   resource_seconds=env['elapsed_seconds'],fidelity=roar.to_dict(orient='records'),
                   scope='Official Electricity demo replication and implementation audit; not full paper-table replication or isolated paper-only reimplementation.')
    (out/'aggregate_results.json').write_text(json.dumps(aggregate,indent=2,allow_nan=False))
    text=['RECALX AUTHOR-CODE REPRODUCTION',
      'Scope: pinned official Electricity notebook executed without changing its code-cell sources or author source files. Runtime-only matplotlib output capture and two Torch CPU threads are execution settings. Newly captured outputs are saved in demo_tabular_executed.ipynb. This is not a paper-only isolated reimplementation.',
      'ACTUAL AUTHOR NOTEBOOK RESULTS',json.dumps(a,indent=2),
      'COMPARISON WITH OUTPUTS STORED IN THE AUTHOR NOTEBOOK',json.dumps(ref,indent=2),
      'The stored outputs are rounded reference observations from an unspecified older environment, not deterministic targets. The current Colab packages are recorded; numerical identity is not assumed.',
      'SEPARATE PROTOCOL SUMMARIES',pd.DataFrame(summaries).to_string(index=False),
      'IMPLEMENTATION AUDIT',json.dumps(audit,indent=2),
      '1. The notebook removes only the first 1000 concatenated rows from calibration evaluation. Other mask repeats of those same original calibration cases remain in evaluation. The disjoint-parent audit excludes all such parent IDs but leaves classifier and temperatures unchanged. This audit validation set was also used for training early stopping, so it is not a new held-out test set.',
      '2. All 500 explained cases are compared against a single first-case reference in the wrapper. Most clean cases are therefore assigned a nonzero perturbation level. Different assigned temperature bins can reflect identity differences rather than masking. The controlled-mask bin map additionally exposes rounding/floor inconsistencies between nominal training strengths and inferred levels.',
      '3. The checkpoint uses state_dict().copy(), a shallow dictionary copy whose tensors share live parameter storage. An independent deterministic probe demonstrates aliasing. We did not silently replace this with deepcopy in the as-is run.',
      '4. Captum receives raw logits and scaled logits, while the paper defines probability-output explanations. The notebook histogram ECE_KL implementation is not the consistent KL calibration estimator named in the paper. These methodological differences limit direct comparison with paper numbers.',
      'PAPER-STYLE CALIBRATION CHECK',
      'The same frozen author-trained model is calibrated on 200 random validation parents with 10 masks per nominal strength. All 2000 rows per bin enter fitting. Evaluation uses 5000 random original test cases, one mask per strength; saved original IDs are disjoint. Original-case split and training still follow the released demo. The calibration metric remains the official histogram diagnostic, so this check does NOT establish numerical reproduction of Table 1.',
      'FIDELITY',roar.to_string(index=False),
      'Remove-and-retrain above follows the released notebook exactly: base seed 42, ranking from the first 500 validation cases, retraining seed [0], removal counts 1..5. It differs from the paper text describing 1000 explanation cases and three retraining seeds. Feature rankings, source issues and sampling differences must be considered before interpreting a reproduced trend.',
      'RESOURCES',json.dumps(env,indent=2),
      'Official code: https://github.com/thomdeck/recalx/tree/222807cbcebb19603b3ae9150675a94ebc8b871b',
      'Paper: https://arxiv.org/abs/2511.10439']
    (out/'RESULTS.txt').write_text('\n\n'.join(text))
    print('REPORT_READY',json.dumps({'test_accuracy':a['test_accuracy'],'protocols':summaries,'clean_misclassified_as_perturbed':audit['clean_inputs_inferred_as_perturbed']}),flush=True)
