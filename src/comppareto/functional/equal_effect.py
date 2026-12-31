"""First-order transfer after projecting within a fitted support."""
from __future__ import annotations
import numpy as np


def length(k:np.ndarray,c:np.ndarray) -> float:
    return float(np.sqrt(max(0,float(c@k@c))))


def projection(k:np.ndarray,target:np.ndarray,protect:np.ndarray,rule:dict) -> tuple:
    """Express the projected direction in coefficients over the original gradients."""
    base=length(k,target)
    if base<rule['floor']:
        return None,dict(reason='target_norm')
    c=target.copy()
    rank=0
    residual=0.
    if protect.size:
        lens=np.array([length(k,z) for z in protect])
        if lens.min()<rule['floor']:
            return None,dict(reason='constraint_norm')
        b=protect/lens[:,None]
        h=b@k@b.T
        e,u=np.linalg.eigh((h+h.T)*.5)
        assert np.isfinite(e).all() and e[-1]>0 and e[0]>-1.e-6
        keep=e>=e[-1]*rule['rcond']
        rank=int(keep.sum())
        v=u[:,keep]
        c=c-((b@k@target)@v/e[keep])@v.T@b
        residual=float((abs(b@k@c)/base).max())
    scale=length(k,c)
    audit=dict(rank=rank,requested=len(protect),fraction=scale/base,residual=residual)
    assert scale/base<=1+1.e-7
    if scale<rule['floor']:
        return None,dict(**audit,reason='projected_norm')
    c=c/scale
    assert abs(length(k,c)-1)<1.e-6
    return c,audit


def basis(j:int,h:int) -> tuple:
    """The projection uses the fit half exclusively. Pair-major TX, IX, TD, ID."""
    a,b=np.arange(4*h,64,8),np.arange(4*(1-h),64,8)
    order=np.array([j,1-j,3-j])
    x=np.eye(64)[a[:,None]+order].transpose(1,0,2)
    means=x.mean(1)
    constraints=dict(none=np.empty((0,64)),mean=means[1:2],X=x[1],joint=np.concatenate(x[1:]))
    return means,constraints,b[:,None]+order


def evaluate(full:np.ndarray,k:np.ndarray,j:int,h:int,kind:str,rule:dict) -> dict:
    means,protect,ids=basis(j,h)
    norms=np.array([length(full,z) for z in means])
    coeff,audit=projection(k,means[0],protect[kind],rule)
    if coeff is None or min(norms)<rule['floor']:
        return dict(audit=audit,values=None)
    assert not np.any(coeff[ids])
    y=(k@coeff)[ids]/norms
    assert y.shape==(8,3) and np.isfinite(y).all()
    return dict(audit=audit,values=y.tolist())


def aggregate(readings:dict,draws:np.ndarray) -> np.ndarray | None:
    if readings['values'] is None:
        return None
    y=np.array(readings['values'])
    y[:,1:]=abs(y[:,1:])
    return np.vstack((y.mean(0),y[draws].mean(1)))


def paired(q:np.ndarray | None,r:np.ndarray | None,rule:dict) -> dict:
    names=['gain','X','D']
    if q is None or r is None:
        return dict(resolved=False,passes=False,interval=False,reason='norm')
    enough=rule['min_valid']
    ok=(q[:,0]>0)&(r[:,0]>0)
    valid=np.stack([ok,ok&(r[:,1]>=rule['reference_floor']),ok&(r[:,2]>=rule['reference_floor'])],1)
    vals=np.zeros_like(q)
    np.divide(q[:,0],r[:,0],out=vals[:,0],where=ok)
    np.divide(q[:,1:],r[:,1:]*vals[:,0,None],out=vals[:,1:],where=valid[:,1:])
    assert np.isfinite(vals).all()
    def interval(x,mask):
        return np.percentile(x[mask],[2.5,97.5]).tolist() if mask.mean()>=enough else None
    joint=valid.all(1)
    out=dict(resolved=bool(joint[0]),passes=False,interval=False,
             jointly_invalid=float(1-joint[1:].mean()),raw=q[0].tolist(),reference=r[0].tolist())
    for i,key in enumerate(names):
        out[key]=dict(value=float(vals[0,i]) if valid[0,i] else None,
                      invalid=float(1-valid[1:,i].mean()),ci=interval(vals[1:,i],valid[1:,i]),
                      joint_ci=interval(vals[1:,i],joint[1:]))
    if joint[0]:
        out['passes']=bool(vals[0,0]>=rule['retain'] and max(vals[0,1:])<1.)
        if out['gain']['joint_ci'] is not None:
            out['interval']=out['passes'] and out['gain']['joint_ci'][0]>=rule['retain'] and max(
                out[k]['joint_ci'][1] for k in ('X','D'))<1.
    return out
