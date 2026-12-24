"""Date-grouped penalty selection with training-only standardization."""
import warnings
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import enet_path, lars_path_gram
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from src.priors import FeaturePriorTS

def splits(n,k,gap,minimum=10):
    """Indices are dates, never ETF rows. Ends are exclusive."""
    edges=np.linspace(0,n,k+2,dtype=int)
    return [(int(a-gap),int(a),int(b)) for a,b in zip(edges[1:-1],edges[2:])
            if a-gap>=minimum and b>a]

def scale(X,Y,V):
    x=X.reshape(-1,X.shape[-1])
    y=Y.ravel()
    v=V.reshape(-1,X.shape[-1])
    scaler=StandardScaler().fit(x)
    return scaler.transform(x),y-y.mean(),scaler.transform(v),float(y.mean())

def path(family,sample,div,alphas,ratio):
    x,y,v,intercept=sample[:4]
    x=np.asfortranarray(x/div)
    gram=np.ascontiguousarray(x.T@x)
    xy=x.T@y
    if family=="ridge":
        eig,Q=np.linalg.eigh(gram)
        coefs=Q@((Q.T@xy)[:,None]/(np.maximum(eig,0)[:,None]+alphas))
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning)
            try:
                _,coefs,_=enet_path(x,y,l1_ratio=ratio,alphas=alphas,precompute=gram,
                                    Xy=xy,max_iter=10000,tol=1e-4,check_input=False)
            except ConvergenceWarning:
                # Identical objective via LARS. Add the elastic L2 term to the Gram.
                # Verify each solution against the original optimality conditions.
                sample_size=len(y)
                cols=[]
                for alpha in alphas:
                    reg=alpha*ratio
                    A=gram+np.eye(len(div))*sample_size*alpha*(1-ratio)
                    # Express the response and L1 threshold in basis points
                    # to avoid premature stopping at small absolute alphas.
                    _,_,coef=lars_path_gram(xy*10000,A,n_samples=sample_size,
                                           alpha_min=reg*10000,method="lasso",return_path=False)
                    coef=coef/10000
                    grad=(A@coef-xy)/sample_size
                    error=np.where(abs(coef)>1e-10,abs(grad+reg*np.sign(coef)),
                                   np.maximum(abs(grad)-reg,0))
                    if not np.isfinite(error).all() or error.max()>1e-7:
                        raise ArithmeticError("Failed LARS optimality check")
                    cols.append(coef)
                coefs=np.column_stack(cols)
                if len(sample)>4:
                    sample[4]["lars_retries"]+=1
    return (v/div)@coefs+intercept

def prepare(X,Y,V,gap):
    cv=splits(len(X),3,gap)
    samples=[(scale(X[:t],Y[:t],X[a:b]),Y[a:b].ravel()) for t,a,b in cv]
    return scale(X,Y,V),samples

def tuned(family,prepared,div):
    full,parts=prepared
    grid=(np.logspace(5,-1,13) if family=="ridge" else
          np.logspace(-1,-5,12 if family=="elasticnet" else 15))
    ratios=[.1,.5,.9] if family=="elasticnet" else [1.]
    # If fewer than two usable validation blocks remain, fix the central grid
    # value by design. Never substitute unpurged folds for missing history.
    attempts={"lars_retries":0}
    best=(np.inf,float(grid[len(grid)//2]),ratios[len(ratios)//2])
    if len(parts)>=2:
        for ratio in ratios:
            loss=np.zeros(len(grid))
            for sample,y in parts:
                pred=path(family,sample+(attempts,),div,grid,ratio)
                loss+=np.mean((pred-y[:,None])**2,axis=0)
            j=int(np.argmin(loss))
            if loss[j]<best[0]:
                best=(loss[j],float(grid[j]),ratio)
    _,alpha,ratio=best
    pred=path(family,full+(attempts,),div,np.array([alpha]),ratio)[:,0]
    return pred,dict(**attempts,alpha=alpha,l1_ratio=None if family=="ridge" else ratio,
                     tuning_splits=len(parts) if len(parts)>=2 else 0)

def meta(Z,y,method="simplex",strength=0.0):
    k=Z.shape[1]
    w0=np.full(k,1/k)
    if not np.isfinite(Z).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite stacking data")
    s=Z.std()
    status="equal" if method=="equal" else "degenerate"
    w=w0
    it=0
    reason=""
    if method not in ("equal","simplex") or strength<0:
        raise ValueError("Unsupported stacking rule")
    if method!="equal" and s>=1e-12:
        A=Z/s
        b=y/s
        def loss(v):
            return np.mean((A@v-b)**2)+strength*np.sum((v-w0)**2)
        def jac(v):
            return 2*(A.T@(A@v-b))/len(b)+2*strength*(v-w0)
        res=minimize(loss,w0,jac=jac,method="SLSQP",bounds=[(0,1)]*k,
                     constraints={"type":"eq","fun":lambda v:v.sum()-1,"jac":lambda v:np.ones(k)},
                     options={"maxiter":500,"ftol":1e-12})
        it=res.nit
        reason=str(res.message)
        if (res.success and np.isfinite(res.x).all() and abs(res.x.sum()-1)<1e-7
            and res.x.min()>=-1e-7 and loss(res.x)<=loss(w0)+1e-9):
            status="optimal"
            w=np.clip(res.x,0,None)
            w=w/w.sum()
        else:
            status="fallback_best"
            w=np.eye(k)[np.argmin(np.mean((Z-y[:,None])**2,axis=0))]
    w=np.where(w>1e-8,w,0)
    w=w/w.sum()
    return w,dict(status=status,iterations=it,solver_message=reason,
                  equal_mse=np.mean((Z@w0-y)**2),oof_mse=np.mean((Z@w-y)**2),
                  max_weight=w.max(),entropy=-np.sum(w[w>0]*np.log(w[w>0])),
                  exact_uniform=bool((w==w0).all()))

def predict(X,Y,V,prior,cfg,baseline=None,method="simplex",strength=0.0):
    gap=cfg["horizon_days"]+cfg["embargo_days"]
    if baseline:
        pred,info=tuned(baseline,prepare(X,Y,V,gap),np.ones(X.shape[-1]))
        return pred,info
    sf=cfg["statsformer"]
    blocks=splits(len(X),sf["inner_folds"],gap)
    if len(blocks)<2:
        raise ValueError("Insufficient stacking history")
    samples=[prepare(X[:t],Y[:t],X[a:b],gap) for t,a,b in blocks]
    y=np.concatenate([Y[a:b].ravel() for t,a,b in blocks])
    final=prepare(X,Y,V,gap)
    specs={}
    for family in ("lasso","ridge"):
        for temp in sf["temperatures"]:
            pen=FeaturePriorTS(prior,temperature=temp,epsilon=sf["epsilon"]).get_penalty()
            if np.ptp(prior)==0:
                pen=np.ones_like(pen)
            specs[f"weighted_{family}__t{temp:g}"]=(family,pen if family=="lasso" else np.sqrt(pen))
    if len(specs)!=8:
        raise ValueError("Expected eight candidate slots")
    unique={}
    columns=[]
    tune={}
    for name,(family,div) in specs.items():
        key=(family,div.tobytes())
        if key not in unique:
            inner=[tuned(family,p,div) for p in samples]
            unique[key]=(np.concatenate([z[0] for z in inner]),[z[1] for z in inner])
        columns.append(unique[key][0])
        tune[name]={"inner":unique[key][1]}
    Z=np.column_stack(columns)
    w,diag=meta(Z,y,method,strength)
    pred=np.zeros(V.shape[0]*V.shape[1])
    for weight,(name,(family,div)) in zip(w,specs.items()):
        diag[name]=weight
        if weight>0:
            preds,tune[name]["full"]=tuned(family,final,div)
            pred+=weight*preds
    diag.update(unique_candidates=len(unique),tuning=tune)
    return pred,diag
