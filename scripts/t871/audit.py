"""Secondary T871 checks specified before the first validation job."""
from __future__ import annotations
import numpy as np
from summary import CFG, RAW, REPORT, load, read, save, rho, interval


def verify_fit(fixed):
    report = {}
    cfg = load(CFG/'mechanism.json')
    with np.load(fixed/'axes.npz', allow_pickle=False) as axes:
        for site, data in load(fixed/'fit.json').items():
            keys = list(data['alpha'])
            assert len(keys) == 23
            ortho, match, overlap = [], [], []
            for k in keys:
                v = axes[site+'_'+k].astype(float)
                ortho.append(float(np.max(np.abs(v.T@v-np.eye(4)))))
                np.testing.assert_allclose(data['gains'][k]*data['alpha'][k],data['radius'])
                for b in keys:
                    if b > k:
                        ratio = ((v.T@axes[site+'_'+b])**2).sum()/4
                        overlap.append(float(abs(data['overlap'][k+'_'+b] - ratio)))
            for s in 'UG':
                scaled = []
                for k in ['T0','I0']:
                    vals = [r['D'] for r in data['fit'] if (r['side'], r['group'], r['stage']) == (s,k,'all')]
                    assert len(vals)==len(cfg['fit'])
                    scaled.append(np.mean(vals)*data['match'][s][k]**2)
                match.append(float(abs(scaled[0]/scaled[1]-1)))
            assert max(ortho+match+overlap)<1e-5
            report[site] = dict(orthogonality=max(ortho), overlap_error=max(overlap), match_error=max(match))
    return report


def audit():
    cfg = load(CFG/'mechanism.json')
    result = load(REPORT/'mechanism-summary.json')
    out = dict(numerical=verify_fit(next(p for p in RAW.glob('*check*') if p.is_dir())))
    rows = {}
    ids = cfg['test']
    for p in RAW.glob('*test*'):
        if p.is_dir():
            rows.update(read(p, load(p/'done.json')['indices']))
    sources = np.array(result['sources'])
    draws = np.random.default_rng(cfg['seed']).integers(0,len(ids),(cfg['resamples'],len(ids)))

    def ci(vec):
        return interval(vec.mean(), vec[draws].mean(1))

    for site in ('o','down'):
        for side in 'UG':
            a = result[site][side]
            primary = a['ranked']['primary']
            keys = primary['keys']
            base = [rows[j,side,'base','-','-'] for j in ids]

            def get(k, stage='all'):
                return [rows[j,side,site,k,stage] for j in ids]

            def diff(k, mode='all', field='loss'):
                def val(r):
                    if type(field) is int:
                        return r['branch'][field]
                    if field=='rest':
                        return (r['loss']*r['n']-r['first'])/(r['n']-1)
                    return r[field]
                return np.array([val(x)-val(b) for x,b in zip(get(k,mode),base)])

            truth = np.column_stack([diff(k) for k in keys])
            mask = np.array([k not in ('T0','I0') for k in keys])
            scores = {k: np.array(x) for k,x in primary['predicted'].items()}
            scores.update({'raw'+q:np.array([a['fit'][k]['all'][q] for k in keys]) for q in 'CDB'})
            drop = {k:float(rho(x[mask],truth.mean(0)[mask])) for k,x in scores.items()}
            by_source = {str(l):{k:float(rho(x,truth[sources==l].mean(0))) for k,x in scores.items()}
                         for l in sorted(set(sources))}
            bound = max(abs(diff('R'+str(i)).mean()) for i in range(3))
            pos, neg = int((truth.mean(0)>bound).sum()),int((truth.mean(0)<-bound).sum())
            counts = dict(original=sum(r['correct'] for r in base),
                          zero=sum(r['correct']==0 for r in base), n=sum(r['n'] for r in base),
                          baseline=np.mean([r['loss'] for r in base]))
            for k in keys+[f'R{i}' for i in range(3)]:
                cells = get(k)
                signed = diff(k)
                lost = np.array([r['lost'] for r in cells])
                new = np.array([r['new'] for r in cells])
                counts[k] = dict(lost=int(lost.sum()), new=int(new.sum()), loss_up=int((signed>0).sum()),
                                 up_with_loss=int(((signed>0)&(lost>0)).sum()),
                                 net_per_scene=ci((lost-new)/np.array([r['n'] for r in cells])))
                assert all(r['dose']==result[site]['alpha'][k] for r in cells)
                if k in ('T0','I0'):
                    for mode in ('cond','pred','hook','matched'):
                        expected = result[site]['alpha'][k]
                        if mode=='matched':
                            expected *= result[site]['match'][side][k]
                        assert all(r['dose']==expected for r in get(k,mode))
                    for field in ['loss','first']+list(range(1+(side=='G'))):
                        np.testing.assert_allclose(diff(k,'hook',field),diff(k,'all',field),atol=1e-4,rtol=0)
            own, other = ('T0','I0') if side=='U' else ('I0','T0')
            contrast = {stage:{str(field):ci(diff(own,stage,field)-diff(other,stage,field))
                               for field in ['loss','first','rest']+list(range(1+(side=='G')))}
                        for stage in ('all','cond','pred','matched')}
            out[site+side] = dict(without_leaders=drop, source=by_source, random_bound=bound,
                                  above=pos, below=neg, counts=counts, contrasts=contrast)
    return out


if __name__=='__main__':
    save(REPORT/'audit.json', audit())
