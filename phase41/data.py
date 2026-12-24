"""Frozen Phase 4.1 inputs. No downloads or stale cache fallback."""
from pathlib import Path
import hashlib
import json
import yaml
import numpy as np
import pandas as pd
from src.features import build_features
from src.priors import load_prior_vector

PRICE_HASH = "30dd504af594943d3c89ad7536ffd8ffee1cc18c1a118e15d50e35434fc48be5"

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def inputs(path):
    cfg = yaml.safe_load(Path("configs/experiment.yaml").read_text(encoding="utf8"))
    if digest(path) != PRICE_HASH:
        raise ValueError("Expected the frozen Phase 4 prices. Version a new snapshot separately.")
    px = pd.read_parquet(path)
    px.index = pd.DatetimeIndex(px.index).as_unit("ns").rename("date")
    u = cfg["universe"]
    if (len(u)!=15 or set(px)!=set(u+[cfg["risk_free_ticker"]]) or
        not px.index.is_unique or not px.index.is_monotonic_increasing or
        px.index[0]!=pd.Timestamp("2018-01-02") or px.index[-1]!=pd.Timestamp("2026-12-17") or
        not np.isfinite(px.to_numpy()).all() or (px[u]<=0).any().any()):
        raise ValueError("Unexpected dates, missing values or invalid prices")
    expected = dict(start_date="2018-01-01",end_date="2026-12-18",horizon_days=5,
                    embargo_days=5,default_train_window=504,test_window_days=63,risk_free_ticker="^IRX")
    if any(cfg[k]!=v for k,v in expected.items()):
        raise ValueError("This runner targets the frozen Phase 4 experiment")
    return cfg,px

def panel(cfg,px,fs):
    u=sorted(cfg["universe"])
    h=cfg["horizon_days"]
    truth=(px[u].shift(-h)/px[u]-1).sub(px[cfg["risk_free_ticker"]]*h/25200,axis=0)
    feats=build_features(px,u,high_dim=fs=="high_dim_51").set_index(["date","ticker"]).sort_index()
    cols=list(feats.columns)
    if len(cols)!=int(fs.split("_")[-1]) or {"y_true","target_excess_ret","y_pred"} & set(cols):
        raise ValueError("Unexpected features")
    feat_dates=px.index[84:-h]
    complete=pd.MultiIndex.from_product([feat_dates,u],names=["date","ticker"])
    X=feats.loc[complete].to_numpy(dtype=float)
    y=truth.loc[feat_dates].to_numpy(dtype=float)
    if len(X)!=y.size or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Incomplete panel")
    source=Path(cfg["statsformer"]["priors_dir"])/f"{fs}.json"
    ordered=load_prior_vector(cols,source)
    scores=json.loads(source.read_text(encoding="utf8"))["scores"]
    if not np.array_equal(ordered,[scores[k] for k in cols]):
        raise ValueError("Prior mismatch")
    return feat_dates,X.reshape(len(y),len(u),-1),y,cols,scores

def prior(scores,cols,mode,seed):
    vals=np.array(list(scores.values()),float)
    if mode=="shuffled":
        vals=np.random.default_rng(seed).permutation(vals)
    elif mode=="uniform":
        vals[:]=vals.mean()
    elif mode=="inverted":
        vals=vals.min()+vals.max()-vals
    elif mode!="real":
        raise ValueError(mode)
    mapping=dict(zip(scores,vals))
    return np.array([mapping[c] for c in cols])

def specs(cfg):
    seeds=cfg["phase4"]["shuffle_seeds"]
    if seeds!=list(range(10)):
        raise ValueError("Expected ten frozen shuffle seeds")
    for mode in ["real","uniform","inverted","shuffled","ridge","elasticnet","lgbm"]:
        for seed in (seeds if mode=="shuffled" else [-1]):
            for win in (cfg["phase4"]["window_sweep_days"] if mode in ("real","uniform") else [504]):
                yield mode,seed,win

def old_id(fs,mode,seed):
    if mode in ("ridge","elasticnet","lgbm"):
        return f"{fs}__baseline_{mode}__w504"
    label=str(seed) if seed>=0 else "NA"
    return f"{fs}__statsformer_{mode}__s{label}__w504"
