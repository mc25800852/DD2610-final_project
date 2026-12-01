"""Summaries and figures from actual fixed-lambda stability measurements."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER=['0.0','0.001','0.01','0.1','1.0','10.0','inf']
LABELS=['0','.001','.01','.1','1','10','pooled']
METRICS=['beta_rms','beta_max','temperature_rms','temperature_max','shapley_rms','shapley_mae','shapley_max','target_drift','boundary_fraction']
COLORS={50:'#4477aa',200:'#ee7733',500:'#228833'}

def make_report(out):
    out=Path(out);figdir=out/'figures';figdir.mkdir(exist_ok=True)
    raw=pd.read_csv(out/'pair_metrics.csv',dtype={'alpha':str})
    groups=['seed','budget','pair_type','target_mode','alpha']
    seed=raw.groupby(groups,as_index=False)[METRICS].mean()
    seed.to_csv(out/'metrics_per_training_seed.csv',index=False)
    seed.groupby(groups[1:])[METRICS].agg(['mean','std']).to_csv(out/'summary_mean_seed_sd.csv')
    q=raw.groupby(groups)[['beta_max','shapley_max']].quantile(.95).reset_index()
    q.to_csv(out/'pair_max_p95_within_seed.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def plot_pair(pair_type,filename):
        fig,axes=plt.subplots(2,2,figsize=(11,7.2))
        for row,mode in enumerate(['fixed_anchor','refit_pooled']):
            for col,(metric,title) in enumerate([('beta_rms','Inverse-temperature RMS change'),('shapley_rms','Shapley RMS change')]):
                ax=axes[row,col]
                for n in [50,200,500]:
                    part=seed[(seed.pair_type==pair_type)&(seed.target_mode==mode)&(seed.budget==n)]
                    g=part.groupby('alpha')[metric]
                    mean=g.mean().reindex(ORDER);sd=g.std().reindex(ORDER)
                    ax.errorbar(range(7),mean,yerr=sd,marker='o',capsize=2,label=f'n={n}',color=COLORS[n])
                ax.set(title=title+'\n'+mode.replace('_',' '),xlabel='Fixed lambda (pooled = infinity)',ylabel='Absolute numerical change')
                ax.set_xticks(range(7),LABELS);ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3))
                ax.set_ylim(bottom=0)
        axes[0,0].legend();fig.suptitle(pair_type.replace('_',' ').title()+': same calibration pairs for all lambda values')
        fig.tight_layout();fig.savefig(figdir/filename,dpi=160);plt.close(fig)
    plot_pair('one_replacement','neighbor_stability.png')
    plot_pair('independent_subset','resampling_stability.png')
    # Relative change is a ratio of within-seed mean sensitivities, not a mean of noisy ratios.
    relative=[]
    for key,part in seed.groupby(['seed','budget','pair_type','target_mode']):
        base=part[part.alpha=='0.0'].iloc[0]
        for _,r in part.iterrows():
            relative.append(dict(zip(['seed','budget','pair_type','target_mode'],key),alpha=r.alpha,
               beta_rms_ratio=r.beta_rms/base.beta_rms,shapley_rms_ratio=r.shapley_rms/base.shapley_rms,
               temperature_rms_ratio=r.temperature_rms/base.temperature_rms))
    ratios=pd.DataFrame(relative);ratios.to_csv(out/'ratios_vs_unregularized_per_seed.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8))
    for ax,mode in zip(axes,['fixed_anchor','refit_pooled']):
        for n in [50,200,500]:
            g=ratios[(ratios.target_mode==mode)&(ratios.pair_type=='one_replacement')&(ratios.budget==n)].groupby('alpha').shapley_rms_ratio
            ax.errorbar(range(7),g.mean().reindex(ORDER),yerr=g.std().reindex(ORDER),marker='o',capsize=2,label=f'n={n}',color=COLORS[n])
        ax.axhline(1,color='#777777',ls='--',lw=1)
        ax.set(title=mode.replace('_',' '),ylabel='Shapley RMS / unregularized RMS',xlabel='Fixed lambda')
        ax.set_xticks(range(7),LABELS);ax.set_ylim(bottom=0)
    axes[0].legend();fig.tight_layout();fig.savefig(figdir/'relative_shapley_sensitivity.png',dpi=160);plt.close(fig)
    sev=pd.read_csv(out/'severity_changes.csv',dtype={'alpha':str})
    sev_seed=sev.groupby(['seed','budget','pair_type','target_mode','alpha','severity'],as_index=False)[['abs_beta_change','abs_temperature_change']].mean()
    sev_seed.to_csv(out/'severity_mean_per_seed.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8))
    for ax,mode in zip(axes,['fixed_anchor','refit_pooled']):
        for a in ['0.0','0.01','0.1','1.0','inf']:
            g=sev_seed[(sev_seed.budget==50)&(sev_seed.pair_type=='one_replacement')&(sev_seed.target_mode==mode)&(sev_seed.alpha==a)].groupby('severity').abs_beta_change.mean()
            ax.plot(g.index,g,marker='o',label='pooled' if a=='inf' else a)
        ax.set(title=mode.replace('_',' '),xlabel='Removed features out of 7',ylabel='Mean absolute beta change')
        ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3));ax.set_ylim(bottom=0)
    axes[0].legend(title='Fixed lambda',fontsize=8);fig.tight_layout();fig.savefig(figdir/'severity_sensitivity_n50.png',dpi=160);plt.close(fig)
    eligible=raw[raw.bound_eligible].copy()
    eligible['beta_bound_ratio']=eligible.beta_max/eligible.beta_bound.replace(0,np.nan)
    eligible['shapley_bound_ratio']=eligible.shapley_max/eligible.shapley_bound.replace(0,np.nan)
    bound=eligible.groupby(['target_mode','alpha'])[['beta_bound_ratio','shapley_bound_ratio']].agg(['mean','max'])
    bound.to_csv(out/'bound_tightness.csv')
    env=json.loads((out/'environment.json').read_text());validation=json.loads((out/'validation.json').read_text())
    extract=[]
    for pair in ['one_replacement','independent_subset']:
        for mode in ['fixed_anchor','refit_pooled']:
            for n in [50,200,500]:
                for a in ['0.0','0.01','0.1','1.0','inf']:
                    part=seed[(seed.pair_type==pair)&(seed.target_mode==mode)&(seed.budget==n)&(seed.alpha==a)]
                    extract.append(dict(pair_type=pair,target_mode=mode,budget=n,alpha=a,
                       beta_rms=float(part.beta_rms.mean()),beta_seed_sd=float(part.beta_rms.std()),
                       shapley_rms=float(part.shapley_rms.mean()),shapley_seed_sd=float(part.shapley_rms.std()),
                       temperature_rms=float(part.temperature_rms.mean())))
    aggregate=dict(means=extract,validation=validation,elapsed_seconds=env['elapsed_seconds'],
                   rows=len(raw),bounds_loose_note='Ratios check a conservative conditional bound, not its tightness or universal validity.')
    (out/'aggregate_results.json').write_text(json.dumps(aggregate,indent=2,allow_nan=False))
    text=['# Direct fixed-lambda stability experiment',
      'Formal execution: Google Colab CPU on frozen Electricity logits. No classifier retraining, new masks, final-test arrays, CV selection or lambda tuning.',
      'Three frozen classifiers, 50/200/500 sampled calibration cases, 40 pairs per budget. Every base set has a one-original-case replacement neighbor and a separately drawn set. A fixed 500-case anchor is held out from all subsets. Its 500 extra labels make this a conditional mechanistic control, not an equal-label-budget calibration competitor.',
      'The refit-pooled mode recomputes its target on each sampled calibration set. Both modes use identical sample pairs, masks and 96 fixed validation explanation cases (all 128 coalitions, same original predicted class).',
      'Metrics are absolute numerical beta, T=1/beta and Shapley changes, not merely ranking changes. Repetitions are averaged within each training seed; plotted error bars are descriptive SD across three seeds, not 95% confidence intervals. Repeated subsets may overlap and condition on the same finite data pool.',
      '## Main table (mean of within-seed means)',pd.DataFrame(extract).to_string(index=False,float_format=lambda x:f'{x:.7g}'),
      '## Bound audit',json.dumps(validation,indent=2),bound.to_string(),
      'Only single-replacement pairs with fixed positive lambda are covered by the conditional beta/Shapley bounds. Lambda=0 has no such guarantee; independent resampling is an empirical stress test. L is the maximum logit range over the saved calibration and explanation arrays, not a bound over all future inputs. Checking inequalities numerically is a consistency audit, not an independent proof. Complete pooling with a fixed target has exactly zero variation by construction, but need not produce accurate probabilities or faithful explanations.',
      '## Interpretation limits','Fixed-lambda findings do not prove stability of CV-selected lambda, population generalization, improved predictive calibration or explanation fidelity. Those require separate evidence. The earlier Electricity fidelity results remain unchanged.',
      '## Resources',json.dumps(env,indent=2)]
    (out/'RESULTS.txt').write_text('\n\n'.join(text))
    print('REPORT_READY',len(raw),'pair metrics; bound violations',validation['bound_violations'],flush=True)
