"""Run the preregistered extension in Google Colab and archive actual outputs."""
import argparse, hashlib, importlib.metadata, json, os, platform, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
from calibration import self_test
from synthetic import run_synthetic
from tabular import run_tabular,write_json,exact_shapley
from report import make_report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='results')
    parser.add_argument('--synthetic-repeats',type=int,default=40)
    args=parser.parse_args()
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if 'COLAB_RELEASE_TAG' not in os.environ and not Path('/content').exists():
        raise RuntimeError('Formal runs must use Colab. Run unit checks locally without this entry point.')
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    started=time.time()
    environment=dict(execution='Google Colab',platform=platform.platform(),python=sys.version,
                     device=device,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
                     packages={p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','torch','scikit-learn','matplotlib']},
                     config={'seeds':[0,1,2],'calibration_draws':3,'budgets':[50,200,500],
                             'synthetic_repeats':args.synthetic_repeats,'maximum_epochs':30,
                             'shapley_cases':96,'final_metric_cases':3000},
                     source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    write_json(out/'environment.json',environment);print('ENVIRONMENT',environment,flush=True)
    checks=self_test()
    dummy=np.array([[[0.,0.],[0.,2.],[0.,0.],[0.,2.]]])
    ph,_,_,err=exact_shapley(dummy,np.array([2,1,1,0]),np.ones(3))
    np.testing.assert_allclose(ph[0,1],0,atol=1e-12)
    checks['shapley_dummy_feature']=True;checks['shapley_efficiency']=err<1e-8
    write_json(out/'validation.json',checks)
    print('VALIDATION',checks,flush=True)
    run_synthetic(out,repeats=args.synthetic_repeats)
    run_tabular(out,device)
    environment['elapsed_seconds']=time.time()-started
    write_json(out/'environment.json',environment)
    summary=make_report(out)
    root=Path(__file__).resolve().parent
    for f in ['THEORY.md','README.md','calibration.py','synthetic.py','tabular.py','report.py','run_experiments.py']:
        if (root/f).exists():shutil.copy2(root/f,out/f)
    manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
    write_json(out/'SHA256SUMS.json',manifest)
    archive=shutil.make_archive(str(out.parent/'ReCalX_Extension_Results'),'zip',out)
    print('ALL_EXPERIMENTS_COMPLETE',archive,flush=True)

if __name__=='__main__':main()
