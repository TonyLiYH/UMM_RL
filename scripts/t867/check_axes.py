"""Independent CPU orthogonality, identity and cross-fold subspace stability checks."""
import numpy as np
from summary import RAW,load,save,REPORT
from hashlib import sha256


def diagnostics(family):
    d=RAW/f't867_{family}_check_fp32_0of1_a1'
    m=load(d/'fit.json')
    result={}
    with np.load(d/'axes.npz',allow_pickle=False) as x:
        assert len(x.files)==20
        for k in x.files:
            v=x[k]
            if k in m:
                assert sha256(v.tobytes()).hexdigest()==m[k]['basis_hash']
            err=float(abs(v.T@v-np.eye(v.shape[1])).max())
            assert err<1.e-4
        for site in ['o','down']:
            def overlap(a,b):
                u=x[site+a][:,:16].astype(float)
                v=x[site+b][:,:16].astype(float)
                return float(np.sum((u.T@v)**2)/16)
            st=[overlap('0'+t,'1'+t) for t in 'TI']
            cross=[overlap(h+'T',h+'I') for h in '01']
            result[site]=dict(same_fold_between_tasks=cross,same_task_between_folds=st)
    return result


if __name__=='__main__':
    table={f:diagnostics(f) for f in ('janus','show')}
    print(table)
    save(REPORT/'subspace-overlap.json',table)
