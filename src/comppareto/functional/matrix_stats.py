"""Read directional transfer from Gram matrices with no dense gradients on disk."""
from __future__ import annotations

import numpy as np


def norm(k: np.ndarray, a: np.ndarray) -> float:
    return float(np.sqrt(max(0.,a @ k @ a)))


def fold_vectors() -> np.ndarray:
    out = np.zeros((2,4,64))
    for i in range(2):
        for j in range(4):
            out[i,j,4*i+j::8] = 1./8
    return out


def compare(k: np.ndarray, full: np.ndarray, p: dict) -> dict:
    assert k.shape==full.shape==(64,64) and np.isfinite(k).all()
    assert p['readings']==['TX','IX','TD','ID']
    eps = p['min_norm']
    a = fold_vectors()
    same = {}
    values = {}
    ix = np.random.default_rng(p['bootstrap_seed']).integers(0,8,(p['bootstrap'],8))
    deleted = np.array([[j for j in range(8) if j!=i] for i in range(8)])
    def cosine(u,v):
        left,right = norm(k,u),norm(k,v)
        if min(left,right)<eps:
            return None
        return float((u @ k @ v)/left/right)
    for j,key in enumerate(p['readings']):
        same[key] = cosine(a[0,j],a[1,j])
    for fold in (0,1):
        rows = values[str(fold)] = {}
        for j,key in enumerate(p['readings']):
            ref,other = a[fold,j],a[fold,j^1]
            target,comp = norm(k,ref),norm(k,other)
            scale = norm(full,ref)
            row = rows[key] = dict(space_norm=target,full_norm=scale,other_norm=comp,
                crossed_train=cosine(ref,other),crossed_test=cosine(a[1-fold,j],other),
                fraction=(target/scale)**2 if scale>=eps else None,
                resolved=min(target,comp,scale)>=eps)
            if not row['resolved']:
                continue
            held = k[4*(1-fold)+j::8]
            own,opposite = held @ ref/target,held @ other/comp
            def delta(indices):
                return own[indices].mean(-1)-abs(opposite[indices].mean(-1))
            raw = float(delta(np.arange(8)))
            draws = delta(ix)
            row.update(own=own.tolist(),other=opposite.tolist(),raw=raw,normalized=raw/scale,
                       within=raw/target,ci=np.quantile(draws,[.025,.975]).tolist(),
                       deleted=delta(deleted).tolist())
    summary = {}
    for j in 'XD':
        cells = [r[k+j] for r in values.values() for k in 'TI']
        summary[j] = dict(point=all(x['resolved'] and x['raw']>0 for x in cells),
                          interval=all(x['resolved'] and x['ci'][0]>0 for x in cells))
    return dict(same=same,folds=values,reciprocal=summary)


def summary(grams: dict, p: dict) -> dict:
    scores = {k:compare(y,grams['full'],p) for k,y in grams.items()}
    diag = grams['full'].diagonal()
    assert np.all(diag>0)
    cover = (grams['spectral'].diagonal()/diag).reshape(16,4)
    return dict(spaces=scores,individual={key:cover[:,j].tolist() for j,key in enumerate(p['readings'])})


def forecast(projection: np.ndarray, plans: dict, scores: dict, p: dict) -> dict:
    assert projection.shape==(64,16) and np.isfinite(projection).all()
    out = {}
    for i,row in plans.items():
        ids = row['test']
        assert ids==scores[i]['test']==list(range(1-int(i),16,2))
        out[i] = {}
        for j,k in enumerate(p['readings']):
            held = projection[j::4][ids]
            dest = out[i][k] = {}
            for arm,v in row['directions'].items():
                pred = held @ v
                prior = scores[i]['checks'][k][arm]
                y = np.array(prior['actual'])
                assert y.shape==pred.shape==(8,) and np.isfinite(y).all()
                denom = abs(y).mean()
                error = float(abs(pred-y).mean()/denom) if denom>=p['min_norm'] else None
                dest[arm] = dict(pred=pred.tolist(),denominator=float(denom),error=error,
                    measured_valid=prior['valid'],
                    valid=bool(prior['valid'] and error is not None and error<p['prediction_tolerance']))
    return out
