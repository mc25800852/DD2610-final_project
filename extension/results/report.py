"""Generate a report from measured CSV files; no hard-coded winning conclusion."""
from pathlib import Path
import base64, html, json, platform, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS={"Uncalibrated":"#777777","Clean TS":"#b8860b","Pooled TS":"#4575b4",
        "ReCalX":"#d6604d","Shrinkage":"#1b9e77","Shrinkage CV":"#1b9e77",
        "Fixed shrinkage":"#984ea3","Random":"#999999"}

def make_report(out):
    out=Path(out);figs=out/'figures';figs.mkdir(exist_ok=True)
    synthetic=pd.read_csv(out/'synthetic.csv')
    real=pd.read_csv(out/'tabular_metrics.csv')
    roar=pd.read_csv(out/'remove_retrain.csv')
    stability=pd.read_csv(out/'ranking_stability.csv')
    details=json.loads((out/'tabular_complete.json').read_text())
    d=len(details['dataset']['features'])
    ranks=json.loads((out/'feature_rankings.json').read_text())
    selected=json.loads((out/'cv_selections.json').read_text())
    measured=json.loads((out/'environment.json').read_text())
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    images=[]
    def save(fig,name):
        fig.tight_layout();fig.savefig(figs/(name+'.png'),dpi=160,bbox_inches='tight')
        plt.close(fig);images.append(name)
    for metric,title in [('excess_nll','Excess expected NLL above the known oracle'),
                         ('beta_mse','Mean squared error of inverse temperatures')]:
        fig,axes=plt.subplots(1,2,figsize=(10,3.8))
        for ax,regime in zip(axes,['similar','different']):
            part=synthetic[synthetic.regime==regime]
            for method in ['ReCalX','Pooled TS','Shrinkage CV','Fixed shrinkage']:
                a=part[part.method==method].groupby('n_per_bin')[metric]
                mean=a.mean();se=a.std()/np.sqrt(a.count())
                ax.errorbar(mean.index,mean,yerr=1.96*se,marker='o',capsize=3,
                            label=method,color=COLORS[method])
            ax.set(xlabel='Independent calibration labels per bin',ylabel=metric,
                   title='Oracle parameters '+regime,xscale='log')
            ax.set_xticks([20,50,200],['20','50','200'])
        axes[0].legend(fontsize=8);fig.suptitle(title,fontsize=11)
        save(fig,'synthetic_'+metric)
    seed_metrics=real.groupby(['seed','budget','method'],as_index=False)[['nll','brier','ece','histogram_kl']].mean()
    seed_metrics.to_csv(out/'metrics_per_training_seed.csv',index=False)
    summary=seed_metrics.groupby(['budget','method'])[['nll','brier','ece']].agg(['mean','std'])
    summary.to_csv(out/'summary_metrics.csv')
    fig,ax=plt.subplots(figsize=(7,4))
    for method,part in seed_metrics.groupby('method',sort=False):
        a=part.groupby('budget').nll
        ax.errorbar(a.mean().index,a.mean(),yerr=a.std(),marker='o',capsize=3,
                    label=method,color=COLORS[method])
    ax.set(xlabel='Unique calibration labels',ylabel='Mean final-test NLL',
           title='Electricity: mean across severities and calibration draws')
    ax.legend(fontsize=8);save(fig,'electricity_nll')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for ax,n in zip(axes,[50,500]):
        for method in ['Uncalibrated','Pooled TS','ReCalX','Shrinkage']:
            p=real[(real.budget==n)&(real.method==method)].groupby('n_removed').nll.mean()
            ax.plot(p.index,p,marker='o',label=method,color=COLORS[method])
        ax.set(xlabel=f'Removed features out of {d}',ylabel='Test NLL',title=str(n)+' calibration labels')
    axes[0].legend(fontsize=8);save(fig,'electricity_severity')
    stable_seed=stability.groupby(['seed','budget','method'],as_index=False)[['spearman','top3_overlap']].mean()
    fig,ax=plt.subplots(figsize=(7,3.8))
    for method in ['Pooled TS','ReCalX','Shrinkage']:
        g=stable_seed[stable_seed.method==method].groupby('budget').spearman
        ax.errorbar(g.mean().index,g.mean(),yerr=g.std(),marker='o',capsize=3,label=method,color=COLORS[method])
    ax.set(xlabel='Unique calibration labels',ylabel='Mean rank correlation',
           title='Exact Shapley ranking stability across calibration draws',ylim=(-1.05,1.05))
    ax.legend();save(fig,'ranking_stability')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for ax,n in zip(axes,[50,500]):
        for method in ['Uncalibrated','Pooled TS','ReCalX','Shrinkage','Random']:
            g=roar[(roar.budget==n)&(roar.method==method)].groupby('n_removed').delta_nll
            ax.errorbar(g.mean().index,g.mean(),yerr=g.std(),marker='o',capsize=2,
                        label=method,color=COLORS[method])
        ax.set(xlabel='Top-ranked features removed',ylabel='Retrained test NLL minus full-model NLL',
               title=str(n)+' calibration labels',xticks=[2,3])
    axes[0].legend(fontsize=7);save(fig,'remove_retrain')
    fig,ax=plt.subplots(figsize=(7,3.8))
    for method in ['Pooled TS','ReCalX','Shrinkage']:
        r=next(r for r in ranks if (r['seed'],r['budget'],r['draw'],r['method'])==(0,50,0,method))
        ax.plot(range(d+1),r['inverse_temperatures'],marker='o',label=method,color=COLORS[method])
    ax.set(xlabel=f'Removed features out of {d}',ylabel='Fitted inverse temperature',
           title='Prespecified example: training seed 0, calibration draw 0, n=50')
    ax.legend();save(fig,'temperature_example')
    pivot=seed_metrics.pivot(index=['seed','budget'],columns='method',values='nll')
    delta=(pivot['Shrinkage']-pivot['ReCalX']).rename('shrinkage_minus_recalx_nll')
    delta_table=delta.groupby('budget').agg(['mean','std','min','max'])
    delta_table.to_csv(out/'paired_nll_differences.csv')
    faith=roar[roar.method.isin(['ReCalX','Shrinkage'])].pivot(index=['seed','budget','n_removed'],columns='method',values='delta_nll')
    faith_delta=(faith['Shrinkage']-faith['ReCalX']).groupby(['budget','n_removed']).agg(['mean','std'])
    faith_delta.to_csv(out/'paired_fidelity_differences.csv')
    synth_summary=synthetic.groupby(['regime','n_per_bin','method'])[['excess_nll','beta_mse']].mean()
    alpha_counts=pd.Series([str(r['selected_alpha']) for r in selected]).value_counts().rename_axis('selected_alpha').to_frame('count')
    alpha_counts.to_csv(out/'alpha_selection_counts.csv')
    aggregate={
      'nll_differences':[{**{'budget':int(n)},**{k:float(v) for k,v in row.items()}} for n,row in delta_table.iterrows()],
      'mean_metrics':[dict(budget=int(n),method=m,nll=float(row[('nll','mean')]),nll_seed_sd=float(row[('nll','std')])) for (n,m),row in summary.iterrows()],
      'fidelity_differences':[dict(budget=int(n),n_removed=int(k),mean=float(row['mean']),seed_sd=float(row['std'])) for (n,k),row in faith_delta.iterrows()],
      'all_class_rankings_preserved':bool(real.groupby(['seed','budget','draw','n_removed']).accuracy.agg(lambda x:x.max()-x.min()).max()<1e-12),
      'max_shapley_efficiency_error':max(r['shapley_efficiency_max_error'] for r in ranks),
      'alpha_counts':{k:int(v) for k,v in alpha_counts['count'].items()},
    }
    (out/'aggregate_results.json').write_text(json.dumps(aggregate,indent=2))
    text=[]
    text.append('# Sharing calibration information for reliable explanations')
    text.append('## Scope and provenance')
    text.append('This is the extension branch of the project. All measurements in this package were generated in the recorded Colab environment. The official ReCalX Electricity CSV is pinned by commit and SHA-256. The supporting MLP uses the official demo architecture with batch size 256 and a corrected deep copy of the best validation checkpoint. This branch is not the separate paper-only isolated reproduction.')
    text.append('## Main measured comparison')
    text.append('Values below are Shrinkage minus ReCalX final-test NLL, after averaging severity levels and calibration draws within each trained seed. Negative is favorable. SD describes three training seeds, not a confidence interval. No checkpoint or alpha is selected on test performance.')
    text.append(delta_table.to_string(float_format=lambda x:format(x,'.6f')))
    for n,row in delta_table.iterrows():
        direction='lower' if row['mean']<0 else 'higher'
        text.append('At '+str(n)+' unique calibration labels, mean NLL is '+direction+' by '+format(abs(row['mean']),'.6f')+'. Per-seed differences range from '+format(row['min'],'.6f')+' to '+format(row['max'],'.6f')+'.')
    text.append('## Explanation fidelity')
    text.append('Below, positive differences mean the shrinkage ranking removed more predictive information under the remove-and-retrain proxy. This proxy is not proof of causal importance. Feature selection uses validation cases; final test cases are excluded from ranking and tuning.')
    text.append(faith_delta.to_string(float_format=lambda x:format(x,'.6f')))
    for key,row in faith_delta.iterrows():
        text.append('Budget '+str(key[0])+', removing '+str(key[1])+' features: shrinkage-minus-ReCalX loss increase '+format(row['mean'],'.6f')+'.')
    text.append('## Controlled calibration simulation')
    text.append('Eight bins have known population inverse temperatures. Each bin receives its own independent labeled observations; these n-per-bin budgets must not be confused with the shared unique-case budgets of the Electricity experiment. The similar regime has beta=0.6 in every bin; the different regime ranges geometrically from 0.25 to 3. Oracle excess NLL uses exact expected log-loss against known conditional probabilities. Error bars in these figures are approximate 95% intervals across independent simulated repetitions.')
    text.append(synth_summary.to_string(float_format=lambda x:format(x,'.6f')))
    text.append('## Protocol and statistical limits')
    text.append('Electricity has seven input features (the eighth CSV column is the label). Severity is the actual number of removed features, 0 through 7; this avoids duplicated severity labels created by rounding nominal 10% steps. Mean replacement uses training-only means. Three perturbation repeats share a parent label and never enter different CV folds. All five methods explain probabilities of the same original predicted class. Exact Shapley uses all 128 coalitions and 96 validation cases; its efficiency identity is checked numerically. The 2- and 3-feature deletion fractions are 28.57% and 42.86%, not exactly 20% and 40%.')
    text.append('The classifier uses random stratified train/validation/calibration/test pools of 60/10/15/15 percent, with train-only preprocessing. Thus this is not an evaluation of future-time deployment on an electricity stream. The tabular dataset is one empirical setting, with three training seeds and three calibration draws; broad superiority and statistical significance are not established. Calibration rank stability alone does not imply fidelity.')
    text.append('The histogram KL diagnostic differs from the consistent calibration estimator in the original paper and is not presented as an exact reproduction of that estimator. The positive inverse-temperature box [0.2,20] matches official temperature bounds [0.05,5]. Bounds, the severity protocol, target class and data split are explicit reproducibility choices.')
    text.append('## Selected regularization and resources')
    text.append(alpha_counts.to_string())
    text.append(json.dumps(measured,indent=2))
    text.append('## Theory and integration')
    text.append('See THEORY.md for convexity, stability, the bias-variance calculation, and the distinction between a fixed and an estimated pooled target. Use the cached logits and original-case IDs to integrate a teammate classifier without mixing calibration and test data. Do not describe this implementation as paper-only isolated work: it was designed with access to the official repository documentation.')
    text.append('## Sources')
    text.append('ReCalX paper: https://arxiv.org/abs/2511.10439')
    text.append('Official code and dataset: https://github.com/thomdeck/recalx/tree/'+details['dataset']['revision'])
    for name in images:
        text.append('!['+name+'](figures/'+name+'.png)')
    md='\n\n'.join(text);(out/'RESULTS.md').write_text(md)
    body=[]
    for line in text:
        if line.startswith('!['):continue
        if line.startswith('# '):body.append('<h1>'+html.escape(line[2:])+'</h1>')
        elif line.startswith('## '):body.append('<h2>'+html.escape(line[3:])+'</h2>')
        else:body.append('<pre>'+html.escape(line)+'</pre>' if '\n' in line else '<p>'+html.escape(line)+'</p>')
    for name in images:
        data=base64.b64encode((figs/(name+'.png')).read_bytes()).decode()
        body.append('<h2>'+html.escape(name.replace('_',' '))+'</h2><img src="data:image/png;base64,'+data+'">')
    page='<!doctype html><meta charset="utf-8"><title>ReCalX extension results</title><style>body{font:16px/1.55 system-ui;margin:45px auto;max-width:1000px;padding:0 24px;color:#17212b}h1{font-size:30px}h2{font-size:22px;margin-top:32px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f6f7;padding:16px;font-size:12px}img{width:100%;height:auto}p{max-width:85ch}</style>'+''.join(body)
    (out/'RESULTS.html').write_text(page)
    print('REPORT_COMPLETE',json.dumps(aggregate),flush=True)
    return aggregate
