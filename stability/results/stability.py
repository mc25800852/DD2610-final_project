"""Fixed-lambda, conditional calibration-sample stability on frozen Colab logits."""
import argparse, hashlib, importlib.metadata, json, math, os, platform, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from calibration import fit_beta, BOUNDS

LAMBDAS=(0.,.001,.01,.1,1.,10.,float('inf'))
BUDGETS=(50,200,500)

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False))

def shapley_matrix(d):
    m=1<<d;w=np.zeros((m,d))
    for j in range(d):
        for s in range(m):
            if not (s>>j)&1:
                weight=1/(d*math.comb(d-1,bin(int(s)).count("1")))
                w[s,j]-=weight;w[s|(1<<j),j]+=weight
    return w

def attributes(logits,counts,beta,w):
    # The binary target is the same original full-input predicted class for all fits.
    target=np.asarray(logits[:,-1]).argmax(1)
    difference=np.asarray(logits[:,:,1]-logits[:,:,0],dtype=np.float64)
    p=expit(difference*np.asarray(beta,dtype=np.float64)[counts][None,:])
    values=np.where(target[:,None]==1,p,1-p)
    phi=values@w
    error=float(np.max(np.abs(phi.sum(1)-(values[:,-1]-values[:,0]))))
    assert error<1e-10
    return phi,values,error

def sample_plan(m,repeats,seed=20261130):
    rng=np.random.default_rng(seed)
    anchor=rng.choice(m,500,replace=False)
    pool=np.setdiff1d(np.arange(m),anchor)
    plan={}
    for n in BUDGETS:
        records=[]
        for rep in range(repeats):
            base=rng.choice(pool,n,replace=False)
            changed=base.copy();position=int(rng.integers(n))
            replacement=int(rng.choice(np.setdiff1d(pool,base)))
            changed[position]=replacement
            independent=rng.choice(pool,n,replace=False)
            assert len(set(base)^set(changed))==2
            assert not np.intersect1d(anchor,base).size
            assert not np.intersect1d(anchor,changed).size
            assert not np.intersect1d(anchor,independent).size
            records.append((base,changed,independent,position))
        plan[n]=records
    return anchor,plan

def fit_grid(bank,labels,ids,anchor_target):
    z=np.asarray(bank[ids],dtype=np.float64);y=np.asarray(labels)[ids]
    n,bins,repeats,classes=z.shape
    pooled=fit_beta(z.reshape(-1,classes),np.repeat(y,bins*repeats))
    yy=np.repeat(y,repeats);result={}
    for mode,target in [('fixed_anchor',anchor_target),('refit_pooled',pooled)]:
        for a in LAMBDAS:
            if np.isinf(a):beta=np.full(bins,target)
            elif a==0 and ('fixed_anchor',a) in result:
                beta=result[('fixed_anchor',a)]['beta'].copy()
            else:beta=np.array([fit_beta(z[:,b].reshape(-1,classes),yy,a,target) for b in range(bins)])
            result[(mode,a)]={'beta':beta,'target':target}
    return result

def rms(a):return float(np.sqrt(np.mean(np.asarray(a)**2)))

def compare(first,second,n,a,pair_type,L):
    db=second['beta']-first['beta'];dt=1/second['beta']-1/first['beta']
    dp=second['phi']-first['phi'];dv=second['values']-first['values']
    da=abs(second['target']-first['target'])
    eligible=pair_type=='one_replacement' and a>0
    beta_bound=phi_bound=None
    if eligible:
        beta_bound=(0. if np.isinf(a) else 2*L/(a*n))+da
        phi_bound=2*L*beta_bound
        assert np.max(np.abs(db))<=beta_bound+1e-8
        assert np.max(np.abs(dp))<=phi_bound+1e-8
    return dict(beta_rms=rms(db),beta_max=float(np.max(np.abs(db))),
                temperature_rms=rms(dt),temperature_max=float(np.max(np.abs(dt))),
                shapley_rms=rms(dp),shapley_mae=float(np.mean(np.abs(dp))),
                shapley_max=float(np.max(np.abs(dp))),coalition_max=float(np.max(np.abs(dv))),
                target_drift=float(da),boundary_fraction=float(np.mean(
                  np.isclose(np.r_[first['beta'],second['beta']],BOUNDS[0])|
                  np.isclose(np.r_[first['beta'],second['beta']],BOUNDS[1]))),
                beta_bound=beta_bound,shapley_bound=phi_bound,bound_eligible=eligible)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',default='inputs');ap.add_argument('--out',default='results')
    ap.add_argument('--repeats',type=int,default=40);args=ap.parse_args()
    if 'COLAB_RELEASE_TAG' not in os.environ and not Path('/content').exists():
        raise RuntimeError('Run the formal experiment in Google Colab.')
    started=time.time();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    src=Path(__file__).parent
    environment=dict(execution='Google Colab',platform=platform.platform(),python=sys.version,
      resource='CPU: cached logits; no classifier training or GPU required',
      packages={p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','matplotlib']},
      config=dict(seeds=[0,1,2],budgets=list(BUDGETS),repetitions=args.repeats,
                  lambdas=[str(a) for a in LAMBDAS],anchor_cases=500,plan_seed=20261130),
      source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in src.glob('*.py')},
      input_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(args.inputs).glob('*') if f.is_file()})
    dump(out/'environment.json',environment)
    print('START',environment['config'],flush=True)
    rows=[];severity=[];longparams=[];seed_audit=[];max_eff=0.
    original_ids=None
    for seed in [0,1,2]:
        data=np.load(Path(args.inputs)/f'seed{seed}.npz')
        bank=data['calibration'];labels=data['calibration_labels'];logits=data['coalitions'];counts=data['counts']
        ids=data['calibration_case_ids'];d=int(round(math.log2(logits.shape[1])))
        assert d==7 and bank.shape[1]==8 and len(np.unique(ids))==len(ids)
        if original_ids is None:original_ids=ids
        else:np.testing.assert_array_equal(original_ids,ids)
        anchor,plan=sample_plan(len(bank),args.repeats)
        z=np.asarray(bank[anchor],dtype=np.float64)
        anchor_target=fit_beta(z.reshape(-1,2),np.repeat(labels[anchor],z.shape[1]*z.shape[2]))
        L=float(max(np.ptp(bank.astype(np.float64),axis=-1).max(),np.ptp(logits.astype(np.float64),axis=-1).max()))
        w=shapley_matrix(d)
        # Save original IDs and positions, not just opaque random seeds.
        saved={'anchor_case_ids':ids[anchor],'explanation_case_ids':data['explanation_case_ids']}
        for n,records in plan.items():
            for t,name in enumerate(['base','neighbor','independent']):
                saved[f'{name}_n{n}_case_ids']=ids[np.stack([r[t] for r in records])]
            saved[f'replaced_position_n{n}']=np.array([r[3] for r in records])
        np.savez_compressed(out/f'case_plan_seed{seed}.npz',**saved)
        seed_audit.append(dict(seed=seed,logit_range_L=L,anchor_beta=anchor_target,
                              calibration_cases=len(bank),anchor_cases=len(anchor),remaining_pool=len(bank)-len(anchor)))
        for n in BUDGETS:
            for rep,record in enumerate(plan[n]):
                fits=[]
                for dataset,ix in zip(['base','neighbor','independent'],record[:3]):
                    grid=fit_grid(bank,labels,ix,anchor_target)
                    for (mode,a),fit in grid.items():
                        fit['phi'],fit['values'],err=attributes(logits,counts,fit['beta'],w);max_eff=max(max_eff,err)
                        for b,beta in enumerate(fit['beta']):
                            longparams.append(dict(seed=seed,budget=n,replicate=rep,dataset=dataset,
                             target_mode=mode,alpha=str(a),severity=b,beta=float(beta),temperature=float(1/beta),target=float(fit['target'])))
                    fits.append(grid)
                for second,pair_type in zip(fits[1:],['one_replacement','independent_subset']):
                    for key,first in fits[0].items():
                        mode,a=key;meta=dict(seed=seed,budget=n,replicate=rep,pair_type=pair_type,target_mode=mode,alpha=str(a))
                        rows.append({**meta,**compare(first,second[key],n,a,pair_type,L)})
                        for b in range(d+1):
                            severity.append(dict(**meta,severity=b,
                              abs_beta_change=float(abs(second[key]['beta'][b]-first['beta'][b])),
                              abs_temperature_change=float(abs(1/second[key]['beta'][b]-1/first['beta'][b]))))
                if (rep+1)%10==0:print('PROGRESS seed',seed,'n',n,'pairs',rep+1,'/',args.repeats,flush=True)
            pd.DataFrame(rows).to_csv(out/'pair_metrics.partial.csv',index=False)
    frame=pd.DataFrame(rows);frame.to_csv(out/'pair_metrics.csv',index=False)
    pd.DataFrame(severity).to_csv(out/'severity_changes.csv',index=False)
    pd.DataFrame(longparams).to_csv(out/'fitted_parameters.csv',index=False)
    assert len(frame)==3*len(BUDGETS)*args.repeats*2*2*len(LAMBDAS)
    assert not frame.loc[frame.bound_eligible,['beta_bound','shapley_bound']].isna().any().any()
    assert (frame.shapley_max<=2*frame.coalition_max+1e-10).all()
    # Infinite fixed-target shrinkage and unregularized mode equivalence are exact controls.
    fixed=frame[(frame.target_mode=='fixed_anchor')&(frame.alpha=='inf')]
    assert fixed[['beta_max','temperature_max','shapley_max']].to_numpy().max()<1e-12
    zero=frame[frame.alpha=='0.0'].pivot(index=['seed','budget','replicate','pair_type'],columns='target_mode',values='shapley_rms')
    np.testing.assert_allclose(zero.fixed_anchor,zero.refit_pooled,atol=1e-12)
    dump(out/'validation.json',dict(max_shapley_efficiency_error=max_eff,
      bound_checks=int(frame.bound_eligible.sum()),bound_violations=0,
      fixed_anchor_complete_pooling_zero_change=True,unregularized_mode_equivalence=True,
      case_plan_original_case_ids_saved=True,no_test_arrays_used=True))
    dump(out/'seed_audit.json',seed_audit)
    environment['elapsed_seconds']=time.time()-started;dump(out/'environment.json',environment)
    from stability_report import make_report
    make_report(out)
    for f in src.glob('*.py'):(out/f.name).write_bytes(f.read_bytes())
    dump(out/'SHA256SUMS.json',{str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in out.rglob('*') if f.is_file() and f.name!='SHA256SUMS.json'})
    import shutil
    archive=shutil.make_archive(str(out.parent/'ReCalX_Stability_Results'),'zip',out)
    print('STABILITY_COMPLETE',archive,flush=True)

if __name__=='__main__':main()
