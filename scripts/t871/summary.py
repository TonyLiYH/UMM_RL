"""Paired tests. Never fit on a validation scene or the scored candidate family."""
from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

CFG = Path("configs/condition")
REPORT = Path("reports/T871")
RUN = Path("runs/ummfd-1231-d82")
RAW = RUN/"artifacts/raw"
SCORES = ("C", "D", "B", "CD", "CDB")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def save(p, x):
    p.write_text(json.dumps(x, indent=1, allow_nan=False)+'\n')


def rank(x):
    # Average ties, including exact ties after some bootstrap samples.
    return ((x[..., :, None] > x[..., None, :]).sum(-1)
            + .5*(x[..., :, None] == x[..., None, :]).sum(-1))


def rho(pred, obs):
    def unit(x):
        x = rank(x)
        x -= x.mean(axis=-1, keepdims=True)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)
    return (unit(pred)*unit(obs)).sum(-1)


def ridge(x, y, families):
    pred = np.empty(len(y))
    for family in sorted(set(families)):
        held = np.array([f == family for f in families])
        fit = x[~held]
        z = (x - fit.mean(0)) / np.maximum(fit.std(0), 1e-15)
        center = y[~held].mean()
        a = z[~held]
        beta = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (y[~held]-center))
        pred[held] = center + z[held] @ beta
    return pred


def interval(value, draws):
    return [float(value), *np.percentile(draws, [2.5,97.5]).tolist()]


def ranking(keys, features, cal, test, draws):
    cols = {q: np.array([features[k][q] for k in keys]) for q in 'CDB'}
    y = cal.mean(0)
    truth = test.mean(0)
    samples = test[draws].mean(1)
    families = [k[0] for k in keys]
    pred = {q: ridge(np.column_stack([cols[s] for s in q]), y, families) for q in SCORES}
    model = {**pred, **{'raw'+k: v for k, v in cols.items()}}
    stats, boot = {}, {}
    for k, v in model.items():
        boot[k] = rho(v, samples)
        stats[k] = dict(rho=interval(rho(v, truth), boot[k]),
                        sign=float(np.mean(np.sign(v) == np.sign(truth))))
    diffs = {q: interval(stats['CDB']['rho'][0]-stats[q]['rho'][0],
                         boot['CDB']-boot[q]) for q in ('C', 'D', 'B', 'CD')}
    return dict(keys=keys, score=stats, delta=diffs, positive=int((truth > 0).sum()),
                pass_joint=all(diffs[q][1] > 0 for q in ('C', 'B', 'CD')),
                predicted={q: v.tolist() for q, v in pred.items()})


def read(folder, ids):
    result = {}
    for line in (folder/'paired.jsonl').read_text().splitlines():
        r = json.loads(line)
        key = (r['j'], r['side'], r['site'], r['group'], r['stage'])
        assert key not in result and r['j'] in ids and r['side'] in ('U', 'G')
        assert 0 <= r['lost'] <= r['correct'] <= r['n'] and 0 <= r['new'] <= r['n']-r['correct']
        assert len(r['branch']) == (1 if r['side'] == 'U' else 2)
        result[key] = r
    assert len(result) == len(ids)*2*(1+2*(23+8))
    return result


def summarize(data, rows, site, side, cfg, draws, sources):
    keys = list(data['alpha'])
    assert len(keys) == 23 and set(k[0] for k in keys) == set('TIWSR')
    stats = {}
    cal, ids = cfg['cal'], cfg['test']

    def vec(k, stage='all', field='loss', scenes=ids):
        def delta(j):
            a = rows[j,side,site,k,stage]
            b = rows[j,side,'base','-','-']
            assert a['n'] == b['n'] and a['correct'] == b['correct']
            if field == 'lost':
                return a[field]/max(a['correct'], 1)
            if field == 'new':
                return a[field]/a['n']
            if isinstance(field, int):
                return a['branch'][field]-b['branch'][field]
            return a[field]-b[field]
        return np.array([delta(j) for j in scenes])

    def ci(x):
        return interval(x.mean(), x[draws].mean(1))

    stages, ranked, actual, details = {}, {}, {}, {}
    for k in keys:
        per_stage = {}
        for mode in ('all','cond','pred'):
            fit = [r for r in data['fit'] if r['group'] == k and r['side'] == side and r['stage'] == mode]
            assert sorted(r['j'] for r in fit) == sorted(cfg['fit'])
            per_stage[mode] = {q: float(np.mean([r[q] for r in fit])) for q in ('C','D','B','energy')}
            per_stage[mode]['rms_B'] = float(np.mean([r['B']**2 for r in fit])**.5)
        assert abs(per_stage['all']['B'] - sum(per_stage[m]['B'] for m in ('cond','pred'))) < 1e-5
        stats[k] = per_stage['all']
        details[k] = per_stage
        actual[k] = dict(cal=vec(k,scenes=cal).mean(), test=ci(vec(k)), first=ci(vec(k,field='first')),
                         lost=vec(k,field='lost').mean(), new=vec(k,field='new').mean())
        if k not in ('T0', 'I0'):
            continue
        stages[k] = {}
        for m in ('all','cond','pred','matched'):
            assert np.max(np.abs(vec(k,'hook')-vec(k))) <= 1e-4
            stages[k][m] = dict(loss=ci(vec(k,m)), first=ci(vec(k,m,'first')),
                                raw=[ci(vec(k,m,i)) for i in range(1+(side=='G'))],
                                dose=rows[ids[0],side,site,k,m]['dose'])
        for field in ('loss','first'):
            stages[k]['interaction_'+field] = ci(vec(k,'all',field)-vec(k,'cond',field)-vec(k,'pred',field))
    for name, selected in [('primary', [k for k in keys if not k.startswith('R')]), ('all',keys)]:
        yc = np.column_stack([vec(k,scenes=cal) for k in selected])
        yt = np.column_stack([vec(k) for k in selected])
        ranked[name] = ranking(selected, stats, yc, yt, draws)
    own, other = ('T0','I0') if side == 'U' else ('I0','T0')
    rand = np.mean([vec('R'+str(i)) for i in range(3)], axis=0)
    contrast = {m: ci(vec(own,m)-vec(other,m)) for m in ('all','cond','pred','matched')}
    contrast['random'] = ci(vec(own)-rand)
    contrast['stage_difference'] = ci(vec(own,'pred')-vec(other,'pred')-vec(own,'cond')+vec(other,'cond'))
    contrast['by_source'] = {}
    for label in sorted(set(sources)):
        mask = np.array([s == label for s in sources])
        contrast['by_source'][label] = [int(mask.sum()), float((vec(own)-vec(other))[mask].mean())]
    pairs = []
    for a in [k for k in keys if k.startswith(own[0])]:
        for b in [k for k in keys if k.startswith(other[0])]:
            ratio = stats[a]['C']/stats[b]['C']
            if max(ratio,1/ratio) <= cfg['ratio']:
                pairs.append(dict(own=a, other=b, ratio=ratio, delta=ci(vec(a)-vec(b))))
    contrast['matches'] = pairs
    if pairs:
        contrast['energy_matched'] = ci(np.mean([vec(p['own'])-vec(p['other']) for p in pairs],axis=0))
    contrast['passes'] = all(contrast[m][1] > 0 for m in ('all','random'))
    return dict(fit=details, actual=actual, stage=stages, ranked=ranked, contrast=contrast)


def collect():
    cfg = load(CFG/'mechanism.json')
    fixed = next(p for p in RAW.glob('*check*') if p.is_dir() and (p/'done.json').exists())
    for key, value in load(fixed/'locked.json').items():
        assert digest(fixed/key) == value
    fit = load(fixed/'fit.json')
    rows = read(fixed, cfg['cal'])
    sources = {}
    for p in sorted(RAW.glob('*test*')):
        if not (p/'done.json').is_file():
            continue
        meta, done = load(p/'meta.json'), load(p/'done.json')
        assert done['lock'] == digest(fixed/'locked.json')
        assert meta['weights'] == load(fixed/'meta.json')['weights'] == done['weight_hash']
        ids = cfg['test'][meta['shard']::4]
        assert ids == meta['indices'] == done['indices']
        rows.update(read(p,ids))
        sources.update(meta['source'])
    assert len(sources) == len(cfg['test'])
    sources = [sources[str(j)] for j in cfg['test']]
    n = len(sources)
    draws = np.random.default_rng(cfg['seed']).integers(0,n,(cfg['resamples'], n))
    result = dict(lock=digest(fixed/'locked.json'), sources=sources)
    for site in ('o','down'):
        data = fit[site]
        result[site] = {k:v for k,v in data.items() if k != 'fit'}
        for side in ('U','G'):
            result[site][side] = summarize(data, rows, site, side, cfg, draws, sources)
    return result


if __name__ == '__main__':
    save(REPORT/'mechanism-summary.json', collect())
