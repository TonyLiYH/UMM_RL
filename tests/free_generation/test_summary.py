import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('free_summary', Path(__file__).resolve().parents[2]/'scripts/t869/summary.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_net_can_be_zero_after_turnover():
    ref = np.zeros((2, 12, 4), int)
    ref[:,:,0] = 1
    new = ref.copy()
    new[0,0,:2] = [0,1]
    v = module.metrics(ref,new)
    assert v['origin'] == v['right'] == 24
    assert v['lost'] == v['gained'] == 1
    assert v['retained'] == 23


def test_cluster_and_missing():
    z = np.zeros(12)
    ones = np.ones(12)
    draws = np.array([[0,1,2,3,4,5], [0,0,1,1,5,5]])
    assert module.contrast(z,z,draws)['pp'] is None
    assert module.contrast(ones*2,ones,draws)['ci'] == [50.,50.]
