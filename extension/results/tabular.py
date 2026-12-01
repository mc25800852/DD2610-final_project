"""Extension support experiment on Electricity, with four disjoint data pools.

No ImageNet training. The classifier follows the official demo architecture;
batch size is increased to 256. This is a support model for the extension and
does not claim to be the team's separate full reproduction or isolated branch.
"""
import copy, hashlib, json, math, random, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from calibration import fit_methods, probability_metrics, METHODS

REVISION = "222807cbcebb19603b3ae9150675a94ebc8b871b"
DATA_URL = "https://raw.githubusercontent.com/thomdeck/recalx/"+REVISION+"/data/electricity.csv"

def write_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False));temp.replace(path)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

class MLP(nn.Module):
    def __init__(self, d, classes=2):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Dropout(.2),
                               nn.Linear(64,64),nn.ReLU(),nn.Dropout(.2),
                               nn.Linear(64,64),nn.ReLU(),nn.Dropout(.2),
                               nn.Linear(64,classes))
    def forward(self,x):return self.net(x)

def predict(model, x, device, batch=4096):
    model.eval();result=[]
    with torch.no_grad():
        for i in range(0,len(x),batch):
            t=torch.as_tensor(x[i:i+batch],dtype=torch.float32,device=device)
            result.append(model(t).cpu().numpy())
    return np.concatenate(result)

def train_classifier(X,y,Xv,yv,seed,device,path,max_epochs=30):
    tick=time.time();path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    seed_all(seed);model=MLP(X.shape[1],int(max(y)+1)).to(device)
    if path.exists():
        old=torch.load(path,map_location=device,weights_only=False)
        model.load_state_dict(old['model']);return model,old['training']
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    xt=torch.as_tensor(X,dtype=torch.float32,device=device)
    yt=torch.as_tensor(y,dtype=torch.long,device=device)
    xv=torch.as_tensor(Xv,dtype=torch.float32,device=device)
    yv_t=torch.as_tensor(yv,dtype=torch.long,device=device)
    best=float('inf');state=None;patience=0;history=[]
    for epoch in range(max_epochs):
        model.train();total=0
        for ids in torch.randperm(len(xt),device=device).split(256):
            loss=nn.functional.cross_entropy(model(xt[ids]),yt[ids])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            total+=float(loss.detach().cpu())*len(ids)
        model.eval()
        with torch.no_grad():val=float(nn.functional.cross_entropy(model(xv),yv_t).cpu())
        history.append(dict(epoch=epoch+1,train_nll=total/len(xt),validation_nll=val))
        if val<best-1e-5:
            best=val;state=copy.deepcopy(model.state_dict());patience=0
        else:patience+=1
        if (epoch+1)%10==0:print('TRAIN',path.name,epoch+1,'val NLL',round(val,5),flush=True)
        if patience>=5:break
    model.load_state_dict(state);model.eval()
    training=dict(history=history,best_validation_nll=best,seconds=time.time()-tick,
                  n_train=len(X),n_validation=len(Xv),batch_size=256,seed=seed)
    torch.save({'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                'training':training,'d':X.shape[1]},path)
    return model,training

def prepare_data(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    csv=root/'electricity.csv'
    if not csv.exists():
        urllib.request.urlretrieve(DATA_URL,csv)
    frame=pd.read_csv(csv)
    features=[c for c in frame.columns if c!='class']
    X=frame[features].apply(pd.to_numeric,errors='raise').to_numpy()
    enc=LabelEncoder();y=enc.fit_transform(frame['class']).astype(np.int64)
    ids=np.arange(len(y))
    tr,rest=train_test_split(ids,test_size=.4,stratify=y,random_state=2026)
    val,rest=train_test_split(rest,test_size=.75,stratify=y[rest],random_state=2027)
    cal,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=2028)
    pools={'train':tr,'validation':val,'calibration':cal,'test':te}
    for a,ia in pools.items():
        for b,ib in pools.items():
            if a!=b:assert not np.intersect1d(ia,ib).size
    imputer=SimpleImputer(strategy='median').fit(X[tr])
    scale=StandardScaler().fit(imputer.transform(X[tr]))
    Z=scale.transform(imputer.transform(X)).astype(np.float32)
    means=Z[tr].mean(0)
    np.savez_compressed(root/'splits.npz',**pools,feature_means=means,
                        scaler_mean=scale.mean_,scaler_scale=scale.scale_)
    manifest=dict(dataset='Electricity',source=DATA_URL,revision=REVISION,
                  data_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
                  n_total=len(y),features=features,classes=list(enc.classes_),
                  pool_sizes={k:len(v) for k,v in pools.items()},
                  split_protocol='Random stratified 60/10/15/15 split; not a temporal-generalization test.',
                  imputation='Training-only median',scaling='Training-only StandardScaler')
    write_json(root/'data_manifest.json',manifest)
    return Z,y,pools,means,manifest

def stratified_subset(ids,y,n,seed):
    if n>=len(ids):return np.asarray(ids).copy()
    chosen,_=train_test_split(np.asarray(ids),train_size=n,stratify=y[ids],random_state=seed)
    return chosen

def perturbation_bank(model,X,means,device,seed,repeats=3):
    """Exactly k distinct features removed: k is recorded, never inferred from values."""
    rng=np.random.default_rng(seed);n,d=X.shape
    bank=np.empty((n,d+1,repeats,2),dtype=np.float32)
    for k in range(d+1):
        for r in range(repeats):
            if k==0:xp=X
            else:
                mask=np.argsort(rng.random((n,d)),axis=1)[:,:k]
                xp=X.copy();rows=np.arange(n)[:,None];xp[rows,mask]=means[mask]
            bank[:,k,r]=predict(model,xp,device)
    return bank

def exact_coalitions(model,X,means,device):
    d=X.shape[1]
    if d>12:raise ValueError("Exact enumeration limited to 12 features; use the external-cache adapter for a larger task.")
    ids=np.arange(1<<d)
    visible=((ids[:,None]>>np.arange(d))&1).astype(bool)
    xp=np.where(visible[None,:,:],X[:,None,:],means[None,None,:])
    z=predict(model,xp.reshape(-1,d),device).reshape(len(X),len(ids),2)
    counts=d-visible.sum(1)
    return z,counts

def exact_shapley(logits,counts,beta):
    """Explain the same original predicted class for every calibration method."""
    n,M,C=logits.shape;d=int(round(math.log2(M)))
    targets=logits[:,-1].argmax(1)
    probs=softmax(logits*np.asarray(beta)[counts][None,:,None],axis=-1)
    values=np.take_along_axis(probs,targets[:,None,None],axis=2)[:,:,0]
    phi=np.empty((n,d))
    for j in range(d):
        subset=np.array([s for s in range(M) if not (s>>j)&1])
        size=np.array([bin(int(s)).count("1") for s in subset])
        weights=np.array([1/(d*math.comb(d-1,int(k))) for k in size])
        phi[:,j]=np.sum((values[:,subset|(1<<j)]-values[:,subset])*weights,axis=1)
    error=float(np.max(np.abs(phi.sum(1)-(values[:,-1]-values[:,0]))))
    assert error<1e-8,("Shapley efficiency",error)
    importance=np.mean(np.abs(phi),axis=0)
    ranking=np.argsort(-importance,kind='stable')
    return phi,importance,ranking,error

def run_tabular(out,device,seeds=(0,1,2),draws=3,budgets=(50,200,500),max_epochs=30):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    final=out/'tabular_complete.json'
    if final.exists():return json.loads(final.read_text())
    X,y,pools,means,manifest=prepare_data(out/'data')
    d=X.shape[1];assert d==7,("Electricity feature count changed",d)
    all_results=[];rank_records=[];cv_records=[];retraining=[];training=[]
    # Explanations used for feature selection come from validation, never final test.
    ex_ids=stratified_subset(pools['validation'],y,96,77)
    metric_ids=stratified_subset(pools['test'],y,3000,78)
    np.savez_compressed(out/'data/evaluation_ids.npz',explanation_validation_ids=ex_ids,
                        final_metric_ids=metric_ids)
    for seed in seeds:
        model,traininfo=train_classifier(X[pools['train']],y[pools['train']],
                   X[pools['validation']],y[pools['validation']],seed,device,
                   out/f'checkpoints/classifier_seed{seed}.pt',max_epochs)
        training.append(traininfo);print('BASE_MODEL_READY',seed,traininfo['seconds'],flush=True)
        calfile=out/f'data/bank_seed{seed}.npz'
        if calfile.exists():
            saved=np.load(calfile);calbank=saved['calibration'];testbank=saved['test']
            coalition_logits=saved['coalitions'];counts=saved['counts']
        else:
            calbank=perturbation_bank(model,X[pools['calibration']],means,device,100+seed)
            testbank=perturbation_bank(model,X[metric_ids],means,device,200+seed)
            coalition_logits,counts=exact_coalitions(model,X[ex_ids],means,device)
            np.savez_compressed(calfile,calibration=calbank,test=testbank,
                                coalitions=coalition_logits,counts=counts,
                                calibration_case_ids=pools['calibration'],calibration_labels=y[pools['calibration']],
                                test_case_ids=metric_ids,test_labels=y[metric_ids],
                                explanation_case_ids=ex_ids,explanation_targets=coalition_logits[:,-1].argmax(1))
        calibration_ids=np.arange(len(pools['calibration']));cal_y=y[pools['calibration']]
        selected_for_retrain={}
        for n in budgets:
            for draw in range(draws):
                ids=stratified_subset(calibration_ids,cal_y,n,1000+draw+10*n)
                methods,cv=fit_methods(calbank[ids],cal_y[ids],seed=draw+100*seed)
                cv_records.append(dict(seed=seed,budget=n,draw=draw,**cv))
                for method,beta in methods.items():
                    ph,imp,ranking,eff=exact_shapley(coalition_logits,counts,beta)
                    record=dict(seed=seed,budget=n,draw=draw,method=method,
                         inverse_temperatures=beta.tolist(),importance=imp.tolist(),
                         ranking=ranking.tolist(),shapley_efficiency_max_error=eff)
                    rank_records.append(record)
                    for k in range(d+1):
                        z=testbank[:,k].reshape(-1,2)
                        yy=np.repeat(y[metric_ids],testbank.shape[2])
                        all_results.append(dict(seed=seed,budget=n,draw=draw,method=method,
                              n_removed=k,severity=k/d,
                              **probability_metrics(z,yy,beta[k])))
                    if draw==0 and n in (min(budgets),max(budgets)) and method in ('Uncalibrated','Pooled TS','ReCalX','Shrinkage'):
                        selected_for_retrain[(n,method)]=ranking
                print('CALIBRATION',seed,n,draw,'chosen alpha',cv['selected_alpha'],flush=True)
                pd.DataFrame(all_results).to_csv(out/'tabular_metrics.partial.csv',index=False)
                write_json(out/'cv_selections.partial.json',cv_records)
        # A fixed random ranking is not selected by test performance.
        random_order=np.random.default_rng(2026).permutation(d)
        for n in (min(budgets),max(budgets)):
            selected_for_retrain[(n,'Random')]=random_order
        cleanlog=predict(model,X[metric_ids],device)
        base=probability_metrics(cleanlog,y[metric_ids],1.)
        # Cache by kept feature set; identical rankings across methods share fits.
        for (n,method),ranking in selected_for_retrain.items():
            for k in [2,3]:
                keep=np.array(sorted(set(range(d))-set(ranking[:k])))
                key='_'.join(map(str,keep))
                reduced,info=train_classifier(X[pools['train']][:,keep],y[pools['train']],
                            X[pools['validation']][:,keep],y[pools['validation']],seed,device,
                            out/f'checkpoints/retrain_seed{seed}_keep{key}.pt',max_epochs)
                metrics=probability_metrics(predict(reduced,X[metric_ids][:,keep],device),y[metric_ids],1.)
                retraining.append(dict(seed=seed,budget=n,method=method,n_removed=k,
                          actual_fraction=k/d,removed=ranking[:k].tolist(),
                          test_nll=metrics['nll'],test_accuracy=metrics['accuracy'],
                          delta_nll=metrics['nll']-base['nll'],
                          accuracy_drop=base['accuracy']-metrics['accuracy'],
                          checkpoint=f'retrain_seed{seed}_keep{key}.pt'))
                del reduced
            print('RETRAIN_EVALUATION',seed,n,method,flush=True)
            pd.DataFrame(retraining).to_csv(out/'remove_retrain.partial.csv',index=False)
        del model
        if device=='cuda':torch.cuda.empty_cache()
    pd.DataFrame(all_results).to_csv(out/'tabular_metrics.csv',index=False)
    pd.DataFrame(retraining).to_csv(out/'remove_retrain.csv',index=False)
    write_json(out/'feature_rankings.json',rank_records);write_json(out/'cv_selections.json',cv_records)
    stable=[]
    for seed in seeds:
        for n in budgets:
            for method in METHODS:
                records=[r for r in rank_records if (r['seed'],r['budget'],r['method'])==(seed,n,method)]
                for i in range(len(records)):
                    for j in range(i):
                        a,b=records[i],records[j]
                        stable.append(dict(seed=seed,budget=n,method=method,
                                draw_a=a['draw'],draw_b=b['draw'],
                                spearman=float(spearmanr(a['importance'],b['importance']).statistic),
                                top3_overlap=len(set(a['ranking'][:3])&set(b['ranking'][:3]))/3))
    pd.DataFrame(stable).to_csv(out/'ranking_stability.csv',index=False)
    result=dict(dataset=manifest,training=training,seeds=list(seeds),draws=draws,budgets=list(budgets),
                severity_definition='Actual number removed divided by 7, including all-removed baseline.',
                explanation='Exact 128-coalition Shapley, original predicted class, 96 validation cases; mean absolute attribution.',
                evaluation='3000 final-test cases, 3 perturbations at each of 8 severities.',
                histogram_kl_note='Histogram diagnostic, not the consistent KL estimator in the paper.',
                interpretation='Calibration and rank stability alone do not prove faithful or causal explanations.')
    write_json(final,result);return result
