"""Pair-level contrasts, preserving direction, position, task, fit parity and dose."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import numpy as np

RUN=Path('runs/ummfd-1231-d78')
RAW=RUN/'artifacts/raw'
REPORT=Path('reports/T867')
CFG=Path('configs/condition')
NAMES=['T','I','R0','R1','R2']


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def save(p: Path, d: dict) -> None:
    p.write_text(json.dumps(d,indent=1,allow_nan=False,ensure_ascii=False)+'\n')


def rank(x: list) -> np.ndarray:
    a=np.asarray(x)
    return np.sign(a[:,None]-a).sum(1)


def stats(x: np.ndarray, draws: np.ndarray) -> dict:
    assert x.shape==(8,) and np.isfinite(x).all()
    return dict(mean=float(x.mean()),median=float(np.median(x)),
                positives=int((x>0).sum()),ci=np.quantile(x[draws].mean(1),[.025,.975]).tolist(),
                loo=[float((x.sum()-u)/7) for u in x],pairs=x.tolist())


def task_summary(obj: dict, fit: dict, t: str, h: int, family: str, cfg: dict) -> dict:
    ids=list(range(1-h,16,2))
    draws=np.random.default_rng(cfg['bootstrap_seed']).integers(8,size=(cfg['bootstrap'],8))
    other='I' if t=='T' else 'T'
    count=18 if t=='I' and family=='show' else 2
    def pack(y):
        assert set(y)=={str(i)+q for i in ids for q in 'TI'}
        mat=np.asarray([y[str(i)+t] for i in ids],dtype=float)
        assert mat.shape==(8,count) and np.isfinite(mat).all()
        return mat
    base=pack(obj['base'])
    arms=obj['arms']
    assert len(arms)==30 and obj['restored']
    assert max(obj['zero_error'],obj['replay_error'])<=cfg['replay']
    delta={k:(pack(x['loss'])-base).mean(axis=1) for k,x in arms.items()}
    assert max(abs(delta['sham']))<=cfg['replay']
    def describe(x):
        return stats(x,draws)
    effects={k:describe(z) for k,z in delta.items()}
    coverage=fit['coverage']
    noise=max(obj['zero_error'],obj['replay_error'],float(max(abs(delta['sham']))))
    comparisons={}
    for tag in ['dose0','dose1','drop','keep16']:
        subset=[delta[tag+'_'+s] for s in NAMES]
        own=delta[tag+'_'+t]
        cross=delta[tag+'_'+other]
        rnd=np.mean(subset[2:],axis=0)
        sign=-1 if tag=='keep16' else 1
        diff=sign*(own-cross)
        rel=sign*(own-rnd)
        useful=delta['zero']-own if sign==-1 else own
        a=rank([coverage[n+'16'] for n in NAMES])
        b=rank([float(z.mean())*sign for z in subset])
        comparisons[tag]=dict(own=describe(own),other=describe(cross),random=describe(rnd),
            preference=describe(diff),over_random=describe(rel),benefit=describe(useful),
            coverage_rank_corr=float(np.corrcoef(a,b)[0,1]) if np.ptp(b) else None,
            gate=bool(min(float(x.mean()) for x in [useful,diff,rel])>noise))
    for n in NAMES:
        assert abs(arms['dose0_'+n]['norm']/arms['dose1_'+n]['norm']-2)<.001
    tag='rms'+t+'_'
    own=delta[tag+t]
    alt=delta[tag+other]
    rms=[fit['rms'][q]*arms[tag+q]['alpha'] for q in 'TI']
    assert abs(rms[0]/rms[1]-1)<1e-5
    comparisons['matched_signal']=dict(own=describe(own),other=describe(alt),preference=describe(own-alt),
                                       positive_and_preferred=bool(min(own.mean(),(own-alt).mean())>noise))
    return dict(ids=ids,baseline=describe(base.mean(1)),effects=effects,noise=noise,coverage=coverage,
                comparisons=comparisons,norms={k:v['norm'] for k,v in arms.items()})


def collect(family: str, partial=False) -> dict:
    cfg=load(CFG/'coverage.json')
    fit=RAW/f't867_{family}_check_fp32_0of1_a1'
    locked=load(fit/'locked.json')
    assert all(digest(fit/k)==v for k,v in locked.items())
    meta=load(fit/'fit.json')
    ref=load(CFG/'coverage-reference.json')[family]
    base=load(fit/'baseline.json')
    out={}
    for i in range(4):
        folder=RAW/f't867_{family}_test_fp32_{i}of4_a1'
        if partial and not (folder/'done.json').exists():
            continue
        h=i%2
        label=['o','down'][i//2]+str(h)
        m=load(folder/'meta.json')
        assert m['family']==family and m['shard']==i and m['total']==4
        assert m['weights']==load(fit/'meta.json')['weights']
        assert load(folder/'source.json')==dict(fit=fit.name,sha=digest(fit/'locked.json'))
        obj=load(folder/(label+'.json'))
        assert max(abs(u-v) for k,values in obj['base'].items()
                   for u,v in zip(values,base[k],strict=True))<=cfg['replay']
        for t in 'TI':
            p=label+t
            z=meta[p]
            assert z['residual']<=.05 and z['eig_ratio']>1e-6
            assert max(abs(z['coverage'][s+'16']-v) for s,v in
                       zip([t,'I' if t=='T' else 'T'],ref[p],strict=True))<=cfg['coverage_atol']
            out[p]=task_summary(obj,z,t,h,family,cfg)
    return out


if __name__=='__main__':
    import sys
    partial='--partial' in sys.argv
    results={}
    for fam in ['janus','show']:
        results[fam]=collect(fam,partial)
        for k,r in results[fam].items():
            c=r['comparisons']
            print(fam,k,round(100*r['coverage'][k[-1]+'16'],2),*[int(c[q]['gate']) for q in ['dose0','dose1','drop','keep16']],
                'pos',c['dose0']['own']['positives'], 'gain vs 0',round(c['keep16']['benefit']['mean'],7))
    if not partial:
        save(REPORT/'coverage-summary.json',results)
