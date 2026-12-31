from pathlib import Path
import importlib.util
import numpy as np
import pytest

p=Path(__file__).resolve().parents[2]/'scripts/t868/summary.py'
s=importlib.util.spec_from_file_location('decision',p)
m=importlib.util.module_from_spec(s)
s.loader.exec_module(m)


def test_preservation():
    a=dict(n=10,correct=4,lost=1,gained=2,flips=4,kl=.25)
    b=dict(n=3,correct=0,lost=0,gained=1,flips=1,kl=.5)
    draws=np.tile(np.arange(8), (5,1))
    x=m.summarize([[a,b]]*8,draws)
    assert x['retention']==.75 and x['net']==16 and x['ci_keep']==[.75,.75]
    assert x['kl']==.375
    assert m.summarize([[b,b]]*8,draws)['retention'] is None
    with pytest.raises(AssertionError):
        m.summarize([[dict(a,lost=6),b]]*8,draws)
