import importlib.util
from pathlib import Path
import numpy as np
import pytest

script=Path(__file__).resolve().parents[2]/'scripts/t867/summary.py'
spec=importlib.util.spec_from_file_location('summarizer',script)
analysis=importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_paired_readout():
    x=np.arange(8,dtype=float)-2
    y=analysis.stats(x,np.column_stack([np.arange(8)]*8))
    assert y['mean']==1.5 and y['positives']==5
    assert y['loo'][0]==2
    assert y['ci'][0]<0<y['ci'][1]
    assert np.array_equal(analysis.rank([7.,1.,7.,2.]),[2,-3,2,-1])


def fixture():
    def values(v):
        return {str(i)+t:[10+v]*2 for i in range(1,16,2) for t in 'TI'}
    def arm(v,norm=1):
        return dict(loss=values(v),norm=norm,alpha=.25)
    obj=dict(base=values(0),restored=True,replay_error=0,zero_error=0,arms={})
    d=obj['arms']
    for j,n in enumerate(analysis.NAMES):
        d['dose0_'+n]=arm(1/(1+j),2)
        d['dose1_'+n]=arm(.5/(1+j))
        d['drop_'+n]=arm(2/(1+j))
        d['keep16_'+n]=arm(.3*j)
    for t in 'TI':
        d['rms'+t+'_T']=arm(.5)
        d['rms'+t+'_I']=arm(.1)
        for k in (8,32):
            d['keep'+str(k)+'_'+t]=arm(1)
    d['sham']=arm(0)
    d['zero']=arm(3)
    fit=dict(coverage={n+'16':.9/(i+1) for i,n in enumerate(analysis.NAMES)},rms=dict(T=1,I=1))
    return obj,fit,dict(replay=1e-5,bootstrap_seed=10,bootstrap=40)


def test_sign_controls_and_zero():
    obj,fit,cfg=fixture()
    result=analysis.task_summary(obj,fit,'T',0,'janus',cfg)['comparisons']
    assert all(result[k]['gate'] for k in ['dose0','dose1','keep16','drop'])
    assert result['keep16']['benefit']['mean']==3
    assert result['keep16']['coverage_rank_corr']==pytest.approx(1.)
    assert not analysis.task_summary(obj,fit,'I',0,'janus',cfg)['comparisons']['dose0']['gate']
    for k in ['dose0_T','dose0_I','dose0_R0','dose0_R1','dose0_R2']:
        for v in obj['arms'][k]['loss'].values():
            v[:]=[x-2 for x in v]
    out=analysis.task_summary(obj,fit,'T',0,'janus',cfg)['comparisons']['dose0']
    assert out['preference']['mean']>0 and not out['gate']
    with pytest.raises(AssertionError):
        analysis.task_summary(obj,fit,'T',1,'janus',cfg)
