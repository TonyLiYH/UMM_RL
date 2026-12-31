"""Preservation of previously correct top-1 predictions, with pair-level uncertainty."""
from __future__ import annotations
from pathlib import Path
import json
import hashlib
import numpy as np

RUN=Path('runs/ummfd-1231-d79')
RAW=RUN/'artifacts/raw'
CFG=Path('configs/condition')
REPORT=Path('reports/T868')


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def save(p: Path,d: dict) -> None:
    p.write_text(json.dumps(d,indent=1,allow_nan=False,ensure_ascii=False)+'\n')


def ratio(a: float,b: float):
    return float(a/b) if b>0 else None


def summarize(pairs: list, draws: np.ndarray) -> dict:
    keys=['n','correct','lost','gained','flips']
    assert len(pairs)==8 and all(len(v)==2 for v in pairs)
    arr=np.asarray([[sum(item[k] for item in v) for k in keys] for v in pairs])
    n,c,l,g,f=arr.T
    assert np.all((n>0)&(c>=l)&(c+g<=n)&(l+g<=f)&(f<=n)&(arr.min(axis=1)>=0))
    kl=np.asarray([sum(r['kl'] for r in v)/2 for v in pairs])
    assert np.isfinite(kl).all() and min(kl)>-1e-10
    metrics={k:int(v) for k,v in zip(keys,arr.sum(0),strict=True)}
    retention=ratio(c.sum()-l.sum(),c.sum())
    num=c[draws].sum(1)
    valid=num>0
    b=1-l[draws].sum(1)[valid]/num[valid]
    return dict(**metrics,retained=int(c.sum()-l.sum()),retention=retention,
                net=int(g.sum()-l.sum()),flip_rate=float(f.sum()/n.sum()),kl=float(kl.mean()),
                ci_keep=np.quantile(b,[.025,.975]).tolist() if len(b) else None,
                nonempty=int(valid.sum()),per_pair=arr.tolist(),kl_per_pair=kl.tolist())


def collect(partial=False) -> dict:
    config=load(CFG/'decisions.json')
    draws=np.random.default_rng(config['seed']).integers(8,size=(config['draws'],8))
    results={}
    for shard in range(4):
        path=RAW/f't868_janus_test_fp32_{shard}of4_a1'
        if partial and not (path/'done.json').exists():
            continue
        m=load(path/'meta.json')
        done=load(path/'done.json')
        data=load(path/'decisions.json')
        h=shard%2
        label=['o','down'][shard//2]+str(h)
        ids=list(range(1-h,16,2))
        assert m['label']==label and done['indices']==ids
        assert len(data)==30 and done['weight_hash'] and done['max_error']<=config['atol']
        assert done['replayed']==(len(data)+1)*32
        for t in 'TI':
            keys=[str(i)+t for i in ids]
            report={}
            for arm,d in data.items():
                pairs=[d[k] for k in keys]
                r=summarize(pairs,draws)
                if t=='I':
                    assert r['n']==16*576
                for k in keys:
                    for a,b in zip(d[k],data['sham'][k],strict=True):
                        assert a['n']==b['n'] and a['correct']==b['correct']
                report[arm]=r
            assert report['sham']['flips']==0 and report['sham']['kl']<1e-10
            base=report['sham']['correct']
            diffs={}
            for tag in ('dose0','dose1','drop','keep16'):
                other='I' if t=='T' else 'T'
                a,b=[np.asarray(report[tag+'_'+q]['per_pair']) for q in [t,other]]
                assert a[:,1].sum()==b[:,1].sum()==base
                denom=a[draws,1].sum(1)
                valid=denom>0
                delta=b[:,2]-a[:,2]
                boots=delta[draws].sum(1)[valid]/denom[valid]
                diffs[tag]=dict(own_minus_other=ratio(delta.sum(),base),
                   ci=np.quantile(boots,[.025,.975]).tolist() if len(boots) else None,
                   nonempty=len(boots))
            results[label+t]=dict(ids=ids,arms=report,retention_contrast=diffs)
    return results


if __name__=='__main__':
    import sys
    partial='--partial' in sys.argv
    outputs=collect(partial)
    for label,res in outputs.items():
        t=label[-1]
        arms=res['arms']
        print(label,'correct',arms['sham']['correct'],'of',arms['sham']['n'],'(retained,gained)')
        print([(k,arms[k]['retained'],arms[k]['gained']) for k in
              ['dose0_'+t,'drop_'+t,'keep16_T','keep16_I','zero']])
    if not partial:
        save(REPORT/'decision-summary.json',outputs)
