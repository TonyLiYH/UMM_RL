"""Paired loss of originally correct visual facts in T869. Cluster by unordered pair."""
from pathlib import Path
import hashlib
import json

import numpy as np

from comppareto.functional.free_facts import targets, readout, counts

RUN = Path('runs/ummfd-1231-d80')
RAW = RUN/'artifacts/raw'
REPORT = Path('reports/T869')
CFG = Path('configs/condition')


def load(p: Path):
    return json.loads(p.read_text())


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p: Path, d: dict) -> None:
    p.write_text(json.dumps(d, ensure_ascii=False, allow_nan=False, indent=1)+'\n')


def decode_check(config: dict) -> list:
    rows = targets(config)
    data, baseline, texts = [], {}, {}
    for i in [-1, 0, 1, 2, 3]:
        name = 't869_janus_' + ('check_fp32_0of1' if i < 0 else f'test_fp32_{i}of4') + '_a1'
        path = RAW/name
        done, meta, out = [load(path/(key+'.json')) for key in ('done','meta','values')]
        assert done['replay'] and done['weight_hash'] and meta['verified'] == 882
        fold = max(i, 0)//2
        rep = max(i, 0)%2
        n = 2 if i < 0 else 12
        assert meta['targets'] == rows[:n] and done['indices'] == list(range(n))
        assert meta['fold'] == fold and meta['seed'] == config['seeds'][rep]
        assert meta['fit'] == load(CFG/'decisions.json')['fit_lock']
        assert meta['weight'] == load(CFG/'fact-transfer.json')['plans']['janus']['o']['sha']
        assert list(out) == (['sham','dose0_I'] if i < 0 else config['arms'])
        assert out['sham']['norm'] == 0
        for arm, val in out.items():
            assert len(val['captions']) == n and all(0 < len(t['tokens']) <= config['token_limit'] for t in val['captions'])
            with np.load(path/(arm+'.npz'), allow_pickle=False) as f:
                rgb, codes = f['rgb'], f['codes']
                assert rgb.shape == (n,384,384,3) and codes.shape == (n,576)
                assert codes.min() >= 0 and codes.max() < 16384
                assert val['areas'] == [counts(a,config).tolist() for a in rgb]
                if i >= 0 and arm == 'sham':
                    record = (rgb.tobytes(), codes.tobytes())
                    assert baseline.setdefault(rep, record) == record
                if i >= 0:
                    assert texts.setdefault((fold,arm), val['captions']) == val['captions']
                    if arm == 'sham':
                        assert texts[(0,arm)] == val['captions']
        if i >= 0:
            norms = [q['norm'] for arm,q in out.items() if arm.startswith('dose0_')]
            assert len(norms) == 5 and min(norms) > 0 and max(norms)/min(norms) < 1.0001
            data.append(out)
    return data


def facts(views: list, config: dict, arm: str, task: str, threshold: float) -> np.ndarray:
    rows = targets(config)
    def one(record):
        return [readout(row, record[arm]['areas'][j] if task=='I' else record[arm]['captions'][j]['text'],
                        task, config, threshold) for j,row in enumerate(rows)]
    return np.asarray([one(r) for r in views], dtype=int)


def metrics(ref: np.ndarray, new: np.ndarray) -> dict:
    assert ref.shape == new.shape and ref.shape[1:] == (12,4)
    old = ref[:,:,:2]
    now = new[:,:,:2]
    losses = old*(1-now)
    gains = (1-old)*now
    assert now.sum() == old.sum() - losses.sum() + gains.sum()
    return dict(origin=int(old.sum()), total=int(old.size), lost=int(losses.sum()), gained=int(gains.sum()),
                right=int(now.sum()), retained=int(old.sum()-losses.sum()),
                ordered=int(new[:,:,2].sum()), extra=int(new[:,:,3].sum()),
                per_seed=[int(v.sum()) for v in old], values=new.tolist(),
                losses=losses.sum((0,2)).tolist(), gains=gains.sum((0,2)).tolist())


def contrast(origin: np.ndarray, delta: np.ndarray, draws: np.ndarray) -> dict:
    """Descriptor for ratio of sums. Each block consists of both color orders."""
    assert origin.shape == delta.shape == (12,)
    x, y = [v.reshape(6,2).sum(1) for v in (delta,origin)]
    denom = y[draws].sum(1)
    use = denom > 0
    b = x[draws].sum(1)[use] / denom[use]
    return dict(pp=float(100*x.sum()/y.sum()) if y.sum() else None,
                ci=np.quantile(100*b, [.025,.975]).tolist() if len(b) else None,
                clusters=x.tolist(), valid=int(use.sum()))


def evaluate(config: dict, views: list, task: str, threshold: float, draws: np.ndarray) -> dict:
    if task == 'T':
        views = views[:1]
    ref = facts(views, config, 'sham', task, threshold)
    arms = {k:metrics(ref, facts(views,config,k,task,threshold)) for k in config['arms']}
    def lost(key):
        return np.asarray(arms[key]['losses'])
    origin = ref[:,:,:2].sum((0,2))
    alt = 'I' if task == 'T' else 'T'
    contrasts = {}
    for op in ('dose0','drop','keep16'):
        delta = lost(op+'_'+task) - lost(op+'_'+alt)
        contrasts[op] = contrast(origin, delta, draws)
    mean_random = np.mean([lost('dose0_R'+str(j)) for j in range(3)], axis=0)
    contrasts['random'] = contrast(origin,lost('dose0_'+task)-mean_random,draws)
    contrasts['keep_over_zero'] = contrast(origin,lost('zero')-lost('keep16_'+task),draws)
    weak = min(arms['sham']['per_seed']) < 12
    gate = not weak and all(contrasts[k]['pp']>0 for k in ['dose0','random'])
    return dict(arms=arms, contrasts=contrasts, weak=weak, gate=gate)


def collect():
    cfg = load(CFG/'free.json')
    draws = np.random.default_rng(cfg['draw_seed']).integers(6, size=(cfg['resamples'],6))
    data = decode_check(cfg)
    return {str(h)+t+str(p): evaluate(cfg,data[2*h:2*h+2],t,p,draws)
            for h in [0,1] for t in ['T','I'] for p in ([.02] if t=='T' else cfg['thresholds'])}


if __name__ == '__main__':
    report = collect()
    save(REPORT/'free-summary.json', report)
    for key,row in report.items():
        print(key, row['weak'], row['gate'], row['arms']['sham']['per_seed'],
              [row['contrasts'][x]['pp'] for x in ['dose0','random','drop','keep16','keep_over_zero']])
