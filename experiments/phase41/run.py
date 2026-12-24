"""Replay the frozen artifact ZIP and optionally score the dated refit."""
import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from .data import inputs,panel,specs,old_id,digest,PRICE_HASH
from .portfolio import targets,flat,realized,ic,forensic,sharpe,drawdown
from .analysis import blocks,series,average,contrast,adjust,regimes

SETS=["core_9","high_dim_51"]

def inventory(z,cfg):
    names={}
    for item in z.infolist():
        if item.is_dir():
            continue
        base=item.filename.replace(chr(92),"/").split("/")[-1]
        if base in names or item.file_size>20_000_000:
            raise ValueError(f"Duplicate or oversized artifact {base}")
        names[base]=item
    expected=set()
    for fs in SETS:
        for mode,seed,w in specs(cfg):
            if w!=504:
                continue
            rid=old_id(fs,mode,seed)
            expected.update([rid+"_daily.csv",rid+"_preds.csv"])
            if mode not in ("ridge","elasticnet","lgbm"):
                expected.add(rid+"_weights.csv")
    if set(names)!=expected:
        raise ValueError(f"Missing or extra artifacts {expected.symmetric_difference(names)}")
    return names

def archived(z,names,rid,dates,u,truth):
    def read(kind):
        with z.open(names[rid+"_"+kind+".csv"]) as handle:
            return pd.read_csv(handle,parse_dates=["date"],float_precision="round_trip")
    p=read("preds")
    if p.duplicated(["date","ticker"]).any() or len(p)!=truth.size:
        raise ValueError("Duplicate or missing keys")
    if p.groupby("date").fold.nunique().max()!=1 or not np.array_equal(
            p.groupby("date").fold.first().values,np.arange(len(dates))//63):
        raise ValueError("Fold mismatch")
    x=p.pivot(index="date",columns="ticker",values="y_pred")
    y=p.pivot(index="date",columns="ticker",values="y_true")
    if (not x.index.equals(dates) or list(x.columns)!=u or not np.isfinite(x.to_numpy()).all()
        or not np.allclose(y.to_numpy(),truth,rtol=0,atol=1e-12)):
        raise ValueError("Invalid keys, predictions or labels")
    d=read("daily").set_index("date")
    if not d.index.equals(dates[1:]):
        raise ValueError("Daily dates differ")
    rank=ic(x,truth)
    np.testing.assert_allclose(rank[1:],d.daily_rank_ic,rtol=0,atol=1e-10,equal_nan=True)
    np.testing.assert_allclose(d.gross_ret_std-.0005*d.turnover_std,d.net_ret_5bps,atol=1e-12)
    return x,d,rank

def check_fit(root,cfg):
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf8"))
    if manifest["prices"]!=PRICE_HASH or any(digest(p)!=v for p,v in manifest["files"].items()):
        raise ValueError("Model files or inputs changed since fitting")
    hashes=json.loads((root/"complete.json").read_text(encoding="utf8"))
    expected={f"{fs}_{m}_{s}_{w}{suffix}.csv" for fs in SETS for m,s,w in specs(cfg)
              if m!="lgbm" for suffix in ("","_weights")}
    if set(hashes)!=expected or any(digest(root/k)!=v for k,v in hashes.items()):
        raise ValueError("Incorrect or incomplete forecast bundle")
    return manifest

def score(args):
    cfg,px=inputs(args.prices)
    opts=cfg["phase4"]
    if opts["primary_vol_overlay"] or opts["turnover_cost_scale"]!=1:
        raise ValueError("Primary comparison requires overlay off and cost scale 1")
    u=sorted(cfg["universe"])
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(prices=PRICE_HASH,zip=digest(args.artifacts),config=digest("configs/experiment.yaml"))
    if args.fit:
        meta["fit"]=check_fit(args.fit,cfg)
    (out/"inputs.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    tables={k:[] for k in ("summary","costs","regimes","exposure","folds","inference","window_tests","weights")}
    boot={n:blocks(n,opts) for n in [1649,1650,1654]}
    daily_dir=out/"daily"
    daily_dir.mkdir()
    with zipfile.ZipFile(args.artifacts) as z:
        names=inventory(z,cfg)
        for fs in SETS:
            dates,X,Y,cols,scores=panel(cfg,px,fs)
            dates,truth=dates[514:],Y[514:]
            if len(dates)!=1650 or dates[0]!=pd.Timestamp("2020-05-19"):
                raise ValueError("Wrong OOS origin")
            runs={}
            seedpred={}
            def record(stage,mode,seed,w,x,d,rank):
                key=f"s{seed}" if seed>=0 else mode
                info=dict(stage=stage,feature_set=fs,model=key,window_days=w)
                stats=series(d,rank,x.to_numpy(),truth,boot)
                runs.setdefault(stage,{})[key,w]=stats
                if seed>=0:
                    seedpred.setdefault(stage,[]).append(x.to_numpy())
                be=10000*d.gross.mean()/d.turnover.mean() if d.turnover.mean()>0 else np.nan
                tables["summary"].append(dict(**info,days=len(d),n_signals=len(rank),flat=int(flat(x.to_numpy()).sum()),
                    active_ic=np.nanmean(rank),aligned_ic=stats["ic"].mean(),mse=stats["mse"].mean(),
                    gross_sr=sharpe(d.gross),net5=stats["sr"],ann_turnover=d.turnover.mean()*252,
                    gross_mdd=drawdown(d.gross),net_mdd=drawdown(d.net),
                    breakeven_bps=be if be>=0 else np.nan))
                for cost in opts["cost_bps_grid"]:
                    net=d.gross-cost/10000*d.turnover
                    tables["costs"].append(dict(**info,bps=cost,net_sr=sharpe(net),net_mdd=drawdown(net)))
                if stage!="original":
                    for r in regimes(d,dates,rank,px,opts):
                        tables["regimes"].append(dict(**info,**r))
                if stage in ("guard","complete","refit") and key in ("real","uniform","ridge","elasticnet","lgbm") and w==504:
                    d.to_csv(daily_dir/f"{stage}_{fs}_{key}.csv")
            for mode,seed,w in specs(cfg):
                rid=old_id(fs,mode,seed)
                if w==504:
                    x,arch,rank=archived(z,names,rid,dates,u,truth)
                    old,legacy,err=forensic(x,px,5,arch)
                    orig=pd.DataFrame(dict(gross=arch.gross_ret_std,turnover=arch.turnover_std,net=arch.net_ret_5bps))
                    record("original",mode,seed,w,x,orig,rank[1:])
                    safe=targets(x)
                    guard=realized(safe,px,5)
                    record("guard",mode,seed,w,x,guard,rank)
                    record("complete",mode,seed,w,x,realized(safe,px,5,True),rank)
                    bad=(old.sum(axis=1).abs()>.5)
                    inactive=flat(x.to_numpy())
                    tables["exposure"].append(dict(run_id=rid,max_legacy_error=err,
                        flat=int(inactive.sum()),wrong_targets=int(bad.sum()) if err<1e-10 else np.nan,
                        long=int((old.sum(axis=1)>.5).sum()) if err<1e-10 else np.nan,
                        short=int((old.sum(axis=1)<-.5).sum()) if err<1e-10 else np.nan,
                        changed_gross_days=int(((orig.gross-guard.gross).abs()>1e-10).sum()),
                        changed_turnover_days=int(((orig.turnover-guard.turnover).abs()>1e-10).sum()),
                        flat_folds=" ".join(map(str,np.unique(np.flatnonzero(inactive)//63)))))
                    if mode in ("real","uniform","elasticnet"):
                        pd.DataFrame(dict(date=dates,fold=np.arange(len(dates))//63,flat=inactive,
                            legacy_net=old.sum(axis=1).values if err<1e-10 else np.nan,
                            guarded_net=safe.sum(axis=1).values,guarded_gross=safe.abs().sum(axis=1).values,
                            rank_ic=rank)).to_csv(daily_dir/f"signals_{fs}_{mode}.csv",index=False)
                if args.fit:
                    if mode!="lgbm":
                        base=f"{fs}_{mode}_{seed}_{w}"
                        x=pd.read_csv(args.fit/(base+".csv"),index_col=0,parse_dates=[0],float_precision="round_trip")
                        if list(x.columns)!=u or not x.index.equals(dates):
                            raise ValueError("Refit panel mismatch")
                        rank=ic(x,truth)
                        if mode not in ("ridge","elasticnet"):
                            log=pd.read_csv(args.fit/(base+"_weights.csv"))
                            a=log.filter(like="__t").to_numpy()
                            if a.shape!=(27,8) or not np.allclose(a.sum(1),1) or (a<0).any():
                                raise ValueError("Invalid saved weights")
                            tables["weights"].append(dict(feature_set=fs,mode=mode,seed=seed,window_days=w,
                                optimal=log.status.eq("optimal").sum(),fallback=log.status.eq("fallback_best").sum(),
                                degenerate=log.status.eq("degenerate").sum(),uniform=log.exact_uniform.sum(),
                                over50=(a.max(1)>.50).sum(),over90=(a.max(1)>.9).sum(),over99=(a.max(1)>.99).sum(),
                                entropy=log.entropy.mean()))
                    safe=targets(x)
                    record("refit_guard",mode,seed,w,x,realized(safe,px,5),rank)
                    record("refit",mode,seed,w,x,realized(safe,px,5,True),rank)
            for stage,group in runs.items():
                real,uniform=group["real",504],group["uniform",504]
                samples=[group[f"s{i}",504] for i in range(10)]
                avg=average(samples)
                ens=avg.copy()
                ensemble_error=np.mean(seedpred[stage],axis=0)-truth
                ens.update(sr=sharpe(ens["ret"]),bsr=series_boot(ens["ret"],boot),
                           mse=(ensemble_error**2).mean(1),mae=np.abs(ensemble_error).mean(1))
                def pair(label,a,b,family):
                    tables["inference"].append(dict(stage=stage,feature_set=fs,comparison=label,
                                                    family=family,**contrast(a,b)))
                for name in ("uniform","inverted","ridge","elasticnet","lgbm"):
                    pair("real_vs_"+name,real,group[name,504],"primary" if name in ("uniform","ridge") else "secondary")
                pair("real_vs_shuffled_mean",real,ens,"primary" if stage=="original" else "ensemble")
                pair("real_vs_mean_seed",real,avg,"seed_sensitivity" if stage=="original" else "primary")
                for name in ("ridge","elasticnet","lgbm"):
                    pair("uniform_vs_"+name,uniform,group[name,504],"uniform_baselines")
                for i,sample in enumerate(samples):
                    pair(f"real_vs_s{i}",real,sample,"individual_seeds")
                for fold in range(27):
                    m=np.minimum(np.arange(len(real["ret"]))//63,26)==fold
                    a,b=real["ret"],uniform["ret"]
                    tables["folds"].append(dict(stage=stage,feature_set=fs,fold=fold,start=dates[fold*63],
                        days=m.sum(),real=sharpe(a[m]),uniform=sharpe(b[m]),
                        omit_gap=sharpe(a[~m])-sharpe(b[~m])))
                if stage.startswith("refit"):
                    for w in (63,126,252):
                        short,control=group["real",w],group["uniform",w]
                        entry=dict(stage=stage,feature_set=fs,window_days=w,**contrast(short,control))
                        for key,bk in [("sr","bsr"),("ic","bic")]:
                            v=short[key]-control[key]-real[key]+uniform[key]
                            entry[key+"_interaction"]=np.mean(v)
                            delta=short[bk]-control[bk]-real[bk]+uniform[bk]
                            entry[key+"_lo95"],entry[key+"_hi95"]=np.nanpercentile(delta,[2.5,97.5])
                        tables["window_tests"].append(entry)
                print("Analyzed",fs,stage,flush=True)
    for name,rows in tables.items():
        if not rows:
            continue
        df=pd.DataFrame(rows)
        if name=="inference":
            df=pd.concat([adjust(g.copy()) for _,g in df.groupby("stage")],ignore_index=True)
        df.to_csv(out/(name+".csv"),index=False)

def series_boot(r,boot):
    from .analysis import resample
    return resample(r,boot[len(r)],True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices",type=Path,default=Path("data/prices.parquet"))
    parser.add_argument("--artifacts",type=Path,required=True)
    parser.add_argument("--fit",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    score(parser.parse_args())
