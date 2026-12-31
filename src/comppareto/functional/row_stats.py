"""Restricted gradient action from energy and fit-mean projections. No model I/O."""
import numpy as np


def check_rows(energy,cross,g,width,tol):
    m=len(g)
    folds=1 if m==4 else 2
    assert m in (4,64) and energy.shape==(m,width) and cross.shape==(folds,2,m,width)
    assert np.isfinite(energy).all() and np.isfinite(cross).all() and energy.min()>=0
    norm=np.sqrt(g.diagonal())
    err=np.max(abs(energy.sum(1)/g.diagonal()-1))
    for fold in range(folds):
        for task in range(2):
            fit=np.arange(4*fold+task,m,8)
            k=cross[fold,task]
            avg=k[fit].mean(0)
            assert avg.min()>=-1.e-12
            length=np.sqrt(g[np.ix_(fit,fit)].mean())
            assert length>0
            err=max(err,np.max(abs(k.sum(1)-g[:,fit].mean(1))/norm/length))
            bound=np.sqrt(np.maximum(0.,avg)*energy)
            err=max(err,np.max((abs(k)-bound)/norm[:,None]/length))
    assert err<=tol,err
    return float(err)


def scores(rows,fold,j,mode):
    a=rows[4*fold+j::8]
    assert mode in ('raw','unit') and len(a)>0
    if mode=='unit':
        den=a.sum(1,keepdims=True)
        assert den.min()>0
        a=a/den
    return a.mean(0)


def selector(v,n):
    assert v.ndim==1 and np.isfinite(v).all() and 0<n<len(v)
    return np.argsort(-v,kind='stable')[:n]


def transfer(cross,g,fold,j,ids,rule):
    assert len(g)==64
    fit=np.arange(4*fold,64,8)
    test=np.arange(4*(1-fold),64,8)
    ids=np.asarray(ids)
    assert np.array_equal(np.sort(ids),np.unique(ids)) and ids.min()>=0 and ids.max()<cross.shape[-1]
    k=cross[fold,j][:,ids].sum(axis=1)
    length=float(np.sqrt(max(0.,k[fit+j].mean())))
    tasks=[j,1-j,3-j]
    den=np.array([np.sqrt(g[np.ix_(fit+q,fit+q)].mean()) for q in tasks])
    if min(length,den.min())<rule['floor']:
        return dict(values=None,length=length)
    z=k[test[:,None]+tasks]/length/den
    assert z.shape==(8,3) and np.isfinite(z).all()
    return dict(values=z.tolist(),length=length)
