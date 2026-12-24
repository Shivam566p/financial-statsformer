"""Paired HAC, loss tests, circular bootstrap and multiplicity adjustments."""
import numpy as np
import pandas as pd
from scipy.stats import t,false_discovery_control
from .portfolio import sharpe,drawdown

def hac(x,lag=5,h=None):
    x=np.asarray(x,dtype=float)
    n=len(x)
    if n<=max(lag+1,2*(h or 1)) or not np.isfinite(x).all():
        raise ValueError("Short or nonfinite differential")
    e=x-x.mean()
    lrv=e@e/n+sum(2*(1-j/(lag+1))*(e[j:]@e[:-j])/n for j in range(1,lag+1))
    if lrv<=1e-36 or np.ptp(x)==0:
        return np.nan,np.nan
    adj=np.sqrt((n+1-2*h+h*(h-1)/n)/n) if h else np.sqrt((n-1)/n)
    stat=x.mean()/np.sqrt(lrv/n)*adj
    return stat,2*t.sf(abs(stat),n-1)

def blocks(n,p):
    L=p["bootstrap_block_len"]
    rng=np.random.default_rng(p["bootstrap_seed"])
    starts=rng.integers(0,n,size=(p["bootstrap_draws"],(n+L-1)//L))
    return ((starts[:,:,None]+np.arange(L))%n).reshape(len(starts),-1)[:,:n].astype(np.int32)

def resample(v,idx,sr):
    vals=[]
    for i in range(0,len(idx),100):
        z=v[idx[i:i+100]]
        mu=z.mean(axis=1)
        if sr:
            sd=z.std(axis=1,ddof=1)
            mu=np.divide(np.sqrt(252)*mu,sd,out=np.full_like(mu,np.nan),where=sd>1e-12)
        vals.append(mu)
    return np.concatenate(vals)

def series(d,rank,x,y,boot=None):
    r=d.net.to_numpy()
    c=np.nan_to_num(rank)
    err=x-y
    ans=dict(ret=r,ic=c,mse=(err**2).mean(1),mae=np.abs(err).mean(1),sr=sharpe(r))
    if boot is not None:
        ans.update(bsr=resample(r,boot[len(r)],True),bic=resample(c,boot[len(c)],False))
    return ans

def average(seeds):
    # Average individual losses and Sharpe estimates, preserving paired draws.
    return {key:np.mean([s[key] for s in seeds],axis=0) for key in seeds[0]}

def contrast(a,b):
    r=a["ret"]-b["ret"]
    c=a["ic"]-b["ic"]
    row=dict(n_returns=len(r),n_ic=len(c),n_loss=len(a["mse"]),
             sharpe_diff=a["sr"]-b["sr"],mean_return_diff=r.mean(),ic_diff=c.mean())
    for prefix,x in [("ret",r),("ic",c)]:
        row[prefix+"_t"],row[prefix+"_p"]=hac(x)
        row[prefix+"_p10"]=hac(x,10)[1]
    for loss in ["mse","mae"]:
        x=a[loss]-b[loss]
        row[loss+"_diff"]=x.mean()
        row[loss+"_dm"],row[loss+"_p"]=hac(x,4,5)
    if "bsr" in a and "bsr" in b:
        for label,key in [("sharpe","bsr"),("ic","bic")]:
            row[label+"_lo"],row[label+"_hi"]=np.nanpercentile(a[key]-b[key],[2.5,97.5])
    return row

def adjust(df):
    for test in ("ret_p","ic_p","mse_p"):
        df[test+"_by"]=np.nan
        for family in ["secondary","uniform_baselines","individual_seeds"]:
            mask=df.family.eq(family)&df[test].notna()
            if mask.any():
                df.loc[mask,test+"_by"]=false_discovery_control(df.loc[mask,test].to_numpy(),method="by")
    return df

def regimes(d,signal_dates,rank,px,p):
    pooled=np.zeros(len(d),bool)
    windows=[]
    for name,(start,end) in p["event_windows"].items():
        a,b=pd.Timestamp(start),pd.Timestamp(end)
        mask=(d.index>=a)&(d.index<=b)
        pooled|=mask
        expected=px.index[(px.index>=a)&(px.index<=b)]
        partial=(a<px.index.min() or b>px.index.max() or not expected.equals(d.index[mask]))
        windows.append((name,mask,partial))
    windows.extend([("all_shocks",pooled,None),("non_shock",~pooled,None)])
    for name,mask,partial in windows:
        sub=d.loc[mask]
        # IC uses decision dates in the named window. Realizations have their own count.
        if name in p["event_windows"]:
            a,b=map(pd.Timestamp,p["event_windows"][name])
            icmask=(signal_dates>=a)&(signal_dates<=b)
        else:
            icmask=np.zeros(len(signal_dates),bool)
            for a,b in p["event_windows"].values():
                icmask|=(signal_dates>=pd.Timestamp(a))&(signal_dates<=pd.Timestamp(b))
            if name=="non_shock":
                icmask=~icmask
        yield dict(window=name,start=sub.index.min(),end=sub.index.max(),days=len(sub),
                   partial=partial,descriptive=len(sub)<p["descriptive_max_days"],
                   ic_days=icmask.sum(),aligned_ic=np.nan_to_num(rank[icmask]).mean() if icmask.any() else np.nan,
                   net5=sharpe(sub.net) if len(sub)>1 else np.nan,
                   gross_mdd=drawdown(sub.gross) if len(sub) else np.nan)
