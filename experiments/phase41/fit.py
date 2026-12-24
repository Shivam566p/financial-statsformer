"""Produce new predictions on a common calendar. Never overwrite an existing run."""
from pathlib import Path
import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits
from .data import inputs,panel,prior,specs,digest,PRICE_HASH
from .models import predict

def job(arg):
    root,prices,fs,mode,seed,w,method,strength=arg
    with threadpool_limits(limits=1):
        cfg,px=inputs(prices)
        dates,X,Y,cols,scores=panel(cfg,px,fs)
        gap=cfg["horizon_days"]+cfg["embargo_days"]
        first=cfg["default_train_window"]+gap
        step=cfg["test_window_days"]
        baseline=mode if mode in ("ridge","elasticnet") else None
        p=None if baseline else prior(scores,cols,mode,seed)
        preds=[]
        logs=[]
        for f,a in enumerate(range(first,len(dates),step)):
            end=a-gap
            start=end-w
            if start<0 or end-1+cfg["horizon_days"]>=a:
                raise ValueError("Invalid gap")
            v,log=predict(X[start:end],Y[start:end],X[a:a+step],p,cfg,baseline,method,strength)
            preds.append(v.reshape(-1,Y.shape[1]))
            tuning=log.pop("tuning",{})
            logs.append(dict(feature_set=fs,mode=mode,seed=seed,window=w,fold=f,
                             train_start=str(dates[start].date()),train_end=str(dates[end-1].date()),
                             test_start=str(dates[a].date()),**log,tuning=json.dumps(tuning)))
        arr=np.vstack(preds)
        if arr.shape!=Y[first:].shape or not np.isfinite(arr).all():
            raise ValueError("Bad refit")
        name=f"{fs}_{mode}_{seed}_{w}"
        pd.DataFrame(logs).to_csv(root/(name+"_weights.csv"),index=False)
        pd.DataFrame(arr,index=dates[first:],columns=sorted(cfg["universe"])).to_csv(root/(name+".csv"))
        return name

def fit(root,prices,workers,method="simplex",strength=0.0):
    cfg,px=inputs(prices)
    root.mkdir(parents=True,exist_ok=False)
    files=[Path("configs/experiment.yaml"),*Path("data/priors_cache").glob("*.json"),
           *Path("data/priors_cache").glob("prompt*.txt"),*Path("experiments/phase41").glob("*.py"),
           Path("src/features.py"),Path("src/priors.py")]
    info=dict(prices=PRICE_HASH,files={str(f.as_posix()):digest(f) for f in files},
              method=method,strength=strength,python=platform.python_version(),numpy=np.__version__,
              pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
              prior_origin="Retrospective cached scores. Original generation date unverified.")
    (root/"manifest.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    jobs=[(root,prices,fs,m,s,w,method,strength) for fs in ("core_9","high_dim_51")
          for m,s,w in specs(cfg) if m!="lgbm"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(job,jobs):
            print("Completed",result,flush=True)
    hashes={p.name:digest(p) for p in root.glob("*.csv")}
    (root/"complete.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices",type=Path,default=Path("data/prices.parquet"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--method",choices=["simplex","equal"],default="simplex")
    parser.add_argument("--strength",type=float,default=0.)
    args=parser.parse_args()
    fit(args.out,args.prices,args.workers,args.method,args.strength)
