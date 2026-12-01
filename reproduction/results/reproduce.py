"""Execute pinned author notebook cells unchanged; keep separate audits explicit."""
import base64,contextlib,hashlib,importlib.metadata,io,json,os,platform,sys,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def dump(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False))

def stable_nll(logits,y):
    z=np.asarray(logits,dtype=np.float64);m=z.max(1)
    return float(np.mean(m+np.log(np.exp(z-m[:,None]).sum(1))-z[np.arange(len(y)),y]))

def main():
    root=Path(__file__).resolve().parents[1];author=root/'author_code';out=root/'results';out.mkdir(exist_ok=True)
    if not Path('/content').exists():raise RuntimeError('Formal reproduction must run in Colab.')
    os.chdir(author);sys.path.insert(0,str(author));torch.set_num_threads(2)
    started=time.time()
    environment=dict(execution='Google Colab',python=sys.version,platform=platform.platform(),
       device='cuda' if torch.cuda.is_available() else 'cpu',gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','torch','scikit-learn','matplotlib','captum']},
       author_revision='222807cbcebb19603b3ae9150675a94ebc8b871b',
       runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(out/'environment.json',environment)
    original=json.loads((author/'demo_tabular.ipynb').read_text());notebook=json.loads(json.dumps(original))
    ns={'__name__':'__reproduction__'};current=None;figure_num=0;execution_count=0;timings=[]
    def save_show(*args,**kwargs):
        nonlocal figure_num
        for num in plt.get_fignums():
            fig=plt.figure(num);figure_num+=1;file=out/f'author_figure_{figure_num}.png'
            fig.savefig(file,dpi=140,bbox_inches='tight')
            current['outputs'].append({'output_type':'display_data','data':{'image/png':base64.b64encode(file.read_bytes()).decode()},'metadata':{}})
        plt.close('all')
    plt.show=save_show
    # Capture newly executed outputs, never reuse the author's stored outputs.
    for i,cell in enumerate(notebook['cells']):
        if cell['cell_type']!='code':continue
        execution_count+=1;current=cell;cell['execution_count']=execution_count;cell['outputs']=[]
        print('AUTHOR_CELL_START',i,flush=True);tick=time.time();stdout=io.StringIO();stderr=io.StringIO()
        error=None
        try:
            with contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr):
                exec(compile(''.join(cell['source']),f'author_demo_cell_{i}','exec'),ns)
        except Exception as e:
            error=e;cell['outputs'].append({'output_type':'error','ename':type(e).__name__,'evalue':str(e),'traceback':traceback.format_exc().splitlines()})
        for name,stream in [('stdout',stdout),('stderr',stderr)]:
            if stream.getvalue():
                cell['outputs'].append({'output_type':'stream','name':name,'text':stream.getvalue().splitlines(keepends=True)})
                print(stream.getvalue(),flush=True)
        elapsed=time.time()-tick;timings.append(dict(cell=i,seconds=elapsed,completed=error is None))
        (out/'demo_tabular_executed.ipynb').write_text(json.dumps(notebook,indent=1))
        dump(out/'cell_timings.json',timings)
        print('AUTHOR_CELL_END',i,'seconds',round(elapsed,2),flush=True)
        if error is not None:raise error
        if i==5:
            torch.save({'model':{k:v.detach().cpu() for k,v in ns['model'].state_dict().items()},'feature_cols':ns['feature_cols']},out/'author_base_model.pt')
        if i==13:ns['results_df'].to_csv(out/'author_calibration_metrics.csv',index=False)
        if i==17:
            dump(out/'author_feature_rankings.json',dict(features=ns['feature_cols'],uncalibrated_importance=ns['importance_uncal'].tolist(),
                recalx_importance=ns['importance_recalx'].tolist(),uncalibrated_ranking=ns['ranking_uncal'].tolist(),recalx_ranking=ns['ranking_recalx'].tolist()))
    # Audit source identity and save structured actual outputs.
    assert all(a.get('source')==b.get('source') for a,b in zip(original['cells'],notebook['cells']))
    dump(out/'author_results.json',dict(test_accuracy=ns['test_acc'],base_test_nll=ns['base_ce'],
       train_cases=len(ns['y_train']),validation_cases=len(ns['y_val']),test_cases=len(ns['y_test']),
       temperatures=ns['temperatures'].tolist(),standard_temperature=float(ns['T_standard']),
       nominal_strengths=ns['PERTURBATION_STRENGTHS'],
       calibration_summary=ns['summary'].reset_index().to_dict(orient='records'),
       author_notebook_sources_unchanged=True,executed_code_cells=execution_count))
    remove=[]
    for i in range(len(ns['acc_uncal_avg'])):
        for m,ak,ck in [('Uncalibrated','acc_uncal_avg','ce_uncal_avg'),('ReCalX','acc_recalx_avg','ce_recalx_avg')]:
            remove.append(dict(n_removed=i,method=m,test_accuracy=float(ns[ak][i]),test_nll=float(ns[ck][i]),
                              relative_nll_increase=float(ns[ck][i]/ns['base_ce']-1)))
    pd.DataFrame(remove).to_csv(out/'author_remove_retrain.csv',index=False)
    np.savez_compressed(out/'author_evaluation_cache.npz',temperatures=ns['temperatures'],
      **{f'validation_logits_{i}':ns['logits_by_strength'][v] for i,v in enumerate(ns['PERTURBATION_STRENGTHS'])},
      y_validation=ns['y_val'],y_test=ns['y_test'])
    # Recover original-case IDs under the exact author split and record overlap.
    from sklearn.model_selection import train_test_split
    ids=np.arange(len(ns['df']));train,temp=train_test_split(ids,test_size=.3,random_state=42)
    val,test=train_test_split(temp,test_size=.5,random_state=42)
    np.savez_compressed(out/'author_case_ids.npz',train=train,validation=val,test=test)
    n=len(val);cal_size=ns['CAL_SIZE'];repeats=5
    eval_positions=np.arange(n*repeats)[cal_size:]%n
    cal_positions=np.arange(cal_size)%n
    overlap=np.isin(eval_positions,cal_positions)
    # Same fitted temperatures, but exclude ALL repeats of calibration cases.
    from recalx.calibration import softmax,ece,ece_kl,brier_score,temperature_scaling,learn_binned_temperatures
    from recalx.perturbations import compute_perturbed_logits
    audit_rows=[]
    keep=np.arange(n*repeats)%n>=cal_size
    for strength in ns['PERTURBATION_STRENGTHS']:
        logits=ns['logits_by_strength'][strength][keep];yy=np.tile(ns['y_val'],repeats)[keep]
        for method,T in [('Uncalibrated',1.),('Standard TS',ns['T_standard']),('ReCalX',ns['temperatures'][min(int(strength*10),9)])]:
            prob=softmax(logits/T)
            audit_rows.append(dict(strength=strength,method=method,ECE=ece(prob,yy),ECE_KL=ece_kl(prob,yy),
                                   Brier=brier_score(prob,yy),NLL=stable_nll(logits/T,yy)))
    pd.DataFrame(audit_rows).to_csv(out/'audit_disjoint_parent_cases.csv',index=False)
    # Actual clean inputs should have zero perturbation relative to their own originals.
    wrapper=ns['model_recalx'];xt=torch.as_tensor(ns['X_val'][:500],dtype=torch.float32,device=ns['DEVICE'])
    inferred=np.array([wrapper._infer_perturbation_level(xt[i]) for i in range(len(xt))])
    distribution={str(float(v)):int(c) for v,c in zip(*np.unique(inferred,return_counts=True))}
    # Controlled known masks: isolate rounding/binning from the wrong-reference problem.
    reference=torch.arange(7,dtype=torch.float32,device=ns['DEVICE'])+100
    old=wrapper.unperturbed_input;wrapper.set_unperturbed_input(reference)
    bin_map=[]
    for k in range(8):
        xx=reference.clone();xx[:k]=-100
        level=wrapper._infer_perturbation_level(xx);b=min(int(level*10),9)
        bin_map.append(dict(actual_removed=k,inferred_level=level,selected_bin=b,
                           removed_in_calibration_bin=int(ns['PERTURBATION_STRENGTHS'][b]*7)))
    wrapper.unperturbed_input=old
    # state_dict().copy() copies the mapping, not the underlying tensors.
    probe=torch.nn.Linear(1,1);saved=probe.state_dict().copy();before=saved['weight'].clone()
    with torch.no_grad():probe.weight.add_(1.)
    checkpoint_alias=bool(not torch.equal(before,saved['weight']))
    audit=dict(calibration_unique_parent_cases=cal_size,calibration_rows_used_per_bin=cal_size,
      author_eval_rows_per_level=len(eval_positions),overlapping_eval_rows_per_level=int(overlap.sum()),
      overlapping_unique_parent_cases=int(len(np.unique(eval_positions[overlap]))),
      disjoint_audit_eval_rows_per_level=int(keep.sum()),clean_inputs_audited=500,
      clean_inputs_inferred_as_perturbed=int((inferred>0).sum()),clean_inferred_level_counts=distribution,
      controlled_mask_bin_map=bin_map,checkpoint_shallow_copy_alias_demonstrated=checkpoint_alias,
      explanation_target='True class, raw scaled logits (no probability softmax in the Captum callable)',
      paper_vs_demo='Notebook is a released demo, not identical to all paper experiment settings.',
      paper_only_isolated_reimplementation=False)
    dump(out/'implementation_audit.json',audit)
    print('AUDIT_READY',audit,flush=True)
    # Separate, explicitly changed protocol: paper-style 200 parents x 10 masks,
    # held-out 5000 TEST parents, same frozen author-trained model. Not a Table-1 exact reproduction.
    rng=np.random.default_rng(20261201);cal_ix=rng.choice(len(val),200,replace=False)
    test_ix=rng.choice(len(test),5000,replace=False)
    zcal=compute_perturbed_logits(ns['model'],ns['X_val'][cal_ix],ns['y_val'][cal_ix],ns['feature_means'],
       ns['PERTURBATION_STRENGTHS'],n_repeats=10,device=ns['DEVICE'])
    tp=learn_binned_temperatures(zcal,ns['y_val'][cal_ix],ns['PERTURBATION_STRENGTHS'],cal_size=2000)
    ts=temperature_scaling(zcal[0.0],np.tile(ns['y_val'][cal_ix],10))
    ztest=compute_perturbed_logits(ns['model'],ns['X_test'][test_ix],ns['y_test'][test_ix],ns['feature_means'],
       ns['PERTURBATION_STRENGTHS'],n_repeats=1,device=ns['DEVICE'])
    paper_style=[]
    for strength,z in ztest.items():
        yy=ns['y_test'][test_ix]
        for method,T in [('Uncalibrated',1.),('Standard TS',ts),('ReCalX',tp[min(int(strength*10),9)])]:
            prob=softmax(z/T)
            paper_style.append(dict(strength=strength,method=method,ECE=ece(prob,yy),ECE_KL=ece_kl(prob,yy),
                                    Brier=brier_score(prob,yy),NLL=stable_nll(z/T,yy)))
    pd.DataFrame(paper_style).to_csv(out/'paper_style_calibration_check.csv',index=False)
    np.savez_compressed(out/'paper_style_case_ids.npz',calibration_parent_ids=val[cal_ix],test_parent_ids=test[test_ix],temperatures=tp)
    assert not np.intersect1d(val[cal_ix],test[test_ix]).size
    environment['elapsed_seconds']=time.time()-started;dump(out/'environment.json',environment)
    # Ensure downloaded official source files remain byte-for-byte unchanged.
    manifest=json.loads((root/'AUTHOR_SOURCE_MANIFEST.json').read_text())
    assert all(hashlib.sha256((author/n).read_bytes()).hexdigest()==h for n,h in manifest['files'].items())
    dump(out/'validation.json',dict(author_source_files_unchanged=True,notebook_cells_unchanged=True,
      all_author_code_cells_completed=True,executed_notebook_has_no_errors=True,
      paper_style_calibration_test_parent_ids_disjoint=True,checkpoint_alias_audit_passed=checkpoint_alias))
    from reproduction_report import make_report
    make_report(out,root)
    for f in (root/'runner').glob('*.py'):(out/f.name).write_bytes(f.read_bytes())
    dump(out/'SHA256SUMS.json',{str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in out.rglob('*') if f.is_file() and f.name!='SHA256SUMS.json'})
    import shutil
    archive=shutil.make_archive(str(root/'ReCalX_Reproduction_Results'),'zip',out)
    print('REPRODUCTION_COMPLETE',archive,flush=True)

if __name__=='__main__':main()
