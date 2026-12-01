"""Controlled statistical calibration experiment, not a surrogate image task.

Each severity bin has n independent binary calibration observations. The oracle
inverse temperature is known. This label budget differs from the real tabular
experiment, whose original labels are shared across perturbation severities.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, xlogy
from sklearn.model_selection import KFold
from calibration import fit_bins, fit_beta, bank_loss, ALPHAS

def make_problem(rng, n, truth):
    # Independent observations and labels across bins, each with its known beta.
    d = rng.normal(0,2,size=(n,len(truth)))
    prob = expit(d*truth[None,:])
    labels = (rng.random(prob.shape)<prob).astype(int)
    logits = np.stack([-d/2,d/2],axis=-1)
    return logits, labels

def fit_synthetic(z,y,alpha):
    B=z.shape[1]
    pooled=fit_beta(z.reshape(-1,2),y.reshape(-1))
    if np.isinf(alpha):return np.full(B,pooled)
    return np.array([fit_beta(z[:,b],y[:,b],alpha,pooled) for b in range(B)])

def select_synthetic(z,y,seed):
    values=np.zeros(len(ALPHAS))
    for tr,va in KFold(3,shuffle=True,random_state=seed).split(z):
        for j,a in enumerate(ALPHAS):
            beta=fit_synthetic(z[tr],y[tr],a)
            d=(z[va,:,1]-z[va,:,0])*beta[None,:]
            values[j]+=float(np.mean(np.logaddexp(0,d)-y[va]*d))/3
    return ALPHAS[int(values.argmin())]

def run_synthetic(out, repeats=40):
    out=Path(out);path=out/'synthetic.csv'
    if path.exists():return pd.read_csv(path)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for regime,truth in [('similar',np.full(8,.6)),('different',np.geomspace(.25,3.,8))]:
        test_d=np.random.default_rng(999).normal(0,2,(6000,8))
        q=expit(test_d*truth)
        oracle=float(np.mean(np.logaddexp(0,test_d*truth)-q*test_d*truth))
        for n in [20,50,200]:
            for rep in range(repeats):
                rng=np.random.default_rng(10000+rep+100*n)
                z,y=make_problem(rng,n,truth)
                selected=select_synthetic(z,y,rep)
                settings=[('ReCalX',0),('Pooled TS',float('inf')),
                          ('Shrinkage CV',selected),('Fixed shrinkage',.1)]
                for name,a in settings:
                    beta=fit_synthetic(z,y,a)
                    d=test_d*beta
                    # Exact expected log-loss against known conditional probs.
                    risk=float(np.mean(np.logaddexp(0,d)-q*d))
                    rows.append(dict(regime=regime,n_per_bin=n,replicate=rep,method=name,
                                     alpha='pooled' if np.isinf(a) else a,
                                     beta_mse=float(np.mean((beta-truth)**2)),
                                     excess_nll=risk-oracle))
            pd.DataFrame(rows).to_csv(path.with_suffix('.partial.csv'),index=False)
            print('SYNTHETIC',regime,'n/bin',n,'replicates',repeats,flush=True)
    df=pd.DataFrame(rows);df.to_csv(path,index=False);return df
