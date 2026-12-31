"""Exploratory arithmetic after the primary results. Does not change any decision."""
import numpy as np
from summary import CFG, RAW, REPORT, load, read, save, interval, rho


def inspect():
    cfg = load(CFG/'mechanism.json')
    x = load(REPORT/'mechanism-summary.json')
    rows = {}
    for p in RAW.glob('*test*'):
        if p.is_dir():
            rows.update(read(p,load(p/'done.json')['indices']))
    ids = cfg['test']
    n = len(ids)
    draw = np.random.default_rng(cfg['seed']).integers(0,n,(cfg['resamples'],n))

    def ci(v):
        return interval(v.mean(), v[draw].mean(1))

    out = {}
    for site in ('o','down'):
        for side in 'UG':
            def records(key):
                return [rows[j,side,site,key,'all'] for j in ids]
            a = x[site][side]
            leader = ['T0','I0'] if side=='U' else ['I0','T0']
            pairs = list(zip(*map(records, leader)))
            delta = np.array([p['loss']-q['loss'] for p,q in pairs])
            first = np.array([(p['first']-q['first'])/p['n'] for p,q in pairs])
            primary = a['ranked']['primary']
            keys = primary['keys']
            loss = np.column_stack([[r['loss']-rows[j,side,'base','-','-']['loss']
                                     for j,r in zip(ids,records(k))] for k in keys])
            joint = np.array(primary['predicted']['CDB'])
            raw = np.array([a['fit'][k]['all']['B'] for k in keys])

            def gain(y):
                return rho(joint,y)-rho(raw,y)

            out[site+side] = dict(total=ci(delta),first_term=ci(first),remaining_term=ci(delta-first),
                                  first_ratio_of_means=float(first.mean()/delta.mean()),
                                  joint_over_raw_B=interval(gain(loss.mean(0)), gain(loss[draw].mean(1))))
            np.testing.assert_allclose(out[site+side]['total'],a['contrast']['all'])
    return out


if __name__ == '__main__':
    save(REPORT/'exploratory.json', inspect())
