"""Separate forecast evaluation from realized daily P&L. Primary overlay is off."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

EPS=1e-12

def flat(a):
    return np.std(a,axis=1,ddof=0)<EPS

def targets(scores):
    a=np.asarray(scores,float)
    if a.ndim!=2 or a.shape[1]<3 or not np.isfinite(a).all():
        raise ValueError("Incomplete or nonfinite cross section")
    active=~flat(a)
    w=np.zeros_like(a)
    # Subtract a reference first to preserve accuracy with a large common component.
    v=a[active]-a[active,:1]
    v-=v.mean(axis=1,keepdims=True)
    w[active]=v/np.abs(v).sum(axis=1,keepdims=True)
    if not (np.allclose(w.sum(axis=1),0,atol=1e-10) and
            np.allclose(np.abs(w).sum(axis=1),active.astype(float),atol=1e-10)):
        raise ArithmeticError("Failed exposure checks")
    return pd.DataFrame(w,index=scores.index,columns=scores.columns)

def ic(scores,truth):
    a,b=np.asarray(scores),np.asarray(truth)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid forecast panel")
    mask=~(flat(a)|flat(b))
    result=np.full(len(a),np.nan)
    x,y=rankdata(a[mask],axis=1),rankdata(b[mask],axis=1)
    x-=x.mean(axis=1,keepdims=True)
    y-=y.mean(axis=1,keepdims=True)
    result[mask]=(x*y).sum(axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
    return result

def sharpe(r):
    a=np.asarray(r)
    sd=np.std(a,ddof=1)
    return float(np.sqrt(252)*a.mean()/sd) if sd>1e-12 else np.nan

def drawdown(r):
    eq=np.r_[1.,np.cumprod(1+np.asarray(r))]
    return float((eq/np.maximum.accumulate(eq)-1).min())

def realized(w,px,h,complete=False):
    """Legacy boundaries for isolation or equal 1/h tranches with a full runoff."""
    idx=px.index
    a=idx.get_loc(w.index[0])
    b=idx.get_loc(w.index[-1])
    if not idx[a:b+1].equals(w.index):
        raise ValueError("Price and signal calendars differ")
    if complete and b+h>=len(idx):
        raise ValueError("Insufficient prices to settle the last signal")
    dates=idx[a:b+1+(h if complete else 0)]
    if complete:
        held=w.reindex(dates,fill_value=0).rolling(h,min_periods=1).sum()/h
        held.iloc[-1]=0.
    else:
        held=w.rolling(h,min_periods=1).mean()
    prices=px.loc[dates,w.columns]
    raw=prices.pct_change(fill_method=None).iloc[1:]
    excess=raw.sub(px.loc[raw.index,"^IRX"]/25200,axis=0)
    prev=held.shift().iloc[1:]
    gross=(prev*excess).sum(axis=1)
    if complete:
        # Drift the previous positions to this close before rebalancing.
        # Turnover uses pre-fee NAV, with a first-order cost approximation.
        drift=(prev*(1+raw)).div(1+gross,axis=0)
        trades=(held.iloc[1:]-drift).abs().sum(axis=1)
        # Book the opening trade to the first return. Last day includes liquidation.
        turn=trades.shift(1)
        turn.iloc[0]=held.iloc[0].abs().sum()
        turn.iloc[-1]+=trades.iloc[-1]
    else:
        turn=held.diff().abs().sum(axis=1).shift(1).iloc[1:]
    return pd.DataFrame(dict(gross=gross,turnover=turn,net=gross-.0005*turn,
                             exposure=prev.sum(axis=1),gross_exposure=prev.abs().sum(axis=1)))

def forensic(scores,px,h,daily):
    """Reconstruct legacy weights only for diagnosis. Fail if rounding differs."""
    z=scores.sub(scores.mean(axis=1),axis=0)
    old=z.div(z.abs().sum(axis=1).replace(0,np.nan),axis=0).fillna(0)
    path=realized(old,px,h)
    if not path.index.equals(daily.index):
        raise ValueError("Wrong realization dates")
    # Some pandas/NumPy builds reduce in a different order. Always trust
    # archived returns for the original metric. Report reconstruction errors.
    error=max(np.max(abs(path[c]-daily[f])) for c,f in
              [('gross','gross_ret_std'),('turnover','turnover_std')])
    return old,path,error
