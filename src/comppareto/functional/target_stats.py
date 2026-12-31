"""Endpoint order is target 0 matched, 0 exchanged, 1 exchanged, 1 matched."""
import numpy as np

XD=np.array([[.5,0,0,.5],[.25,-.25,-.25,.25]])
XY=np.array([[.5,0,0,.5],[0,.5,.5,0]])


def direction(g,floor):
    x,y=np.diag(g)
    if min(x,y)<floor**2:
        return None
    c=g[0,1]/np.sqrt(x*y)
    assert np.isfinite(c) and abs(c)<=1+1.e-8
    return float((1-c)/2)


def individual(g,floor):
    return [direction(g[np.ix_(ids,ids)],floor) for ids in ([0,1],[3,2])]


def checked(g):
    g=np.array(g,dtype=float)
    assert g.shape==(4,4) and np.isfinite(g).all()
    scale=max(float(np.max(np.abs(g))),1.e-16)
    assert np.max(abs(g-g.T))<=1.e-10*scale and np.linalg.eigvalsh(g).min()>=-1.e-8*scale
    return g


def analyze(z,ref,expected,rule,repeats):
    floor=rule['floor']
    g=checked(z['full'])
    errors=z['reconstruction']
    assert len(errors)==4*repeats and np.isfinite(errors).all() and 0<=min(errors)<=max(errors)<=rule['gradient']
    assert len(z['settings'])==repeats
    settings=[checked(v) for v in z['settings']]
    if repeats==1:
        assert np.allclose(settings[0],g,atol=0,rtol=1.e-12)
    masks={t:checked(z[t]) for t in 'TI'}
    for q in masks.values():
        assert np.linalg.eigvalsh(g-q).min()>=-1.e-8*abs(g).max()
    separate=individual(g,floor)
    arms={t:individual(q,floor) for t,q in masks.items()}
    bysetting=[individual(q,floor) for q in settings]
    merged=direction(XY@g@XY.T,floor)
    norms=np.sqrt(ref.diagonal())
    actual=XD@g@XD.T
    if min(norms)<floor or None in [merged,*separate,*arms['T'],*arms['I'],*sum(bysetting,[])]:
        return dict(valid=False,reason='norm')
    replay=float(np.max(abs(actual-ref)/np.outer(norms,norms)))
    a,d=actual[0,0]+actual[1,1]-2*actual[0,1],actual[1,1]
    if min(a,d)<floor**2:
        return dict(valid=False,reason='combined norm')
    ratio=float(d/(a+d))
    err=max(abs(expected['unit']-merged),abs(expected['ratio']-ratio)) if expected else 0.
    return dict(valid=bool(replay<=rule['tolerance'] and err<=rule['replay']),
                reconstruction=max(errors),gram_error=replay,t819_error=err,
                ratio=ratio,merged=merged,separate=separate,bysetting=bysetting,arms=arms)
