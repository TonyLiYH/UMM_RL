"""The held group cannot tune its own score. Bootstrap pairs must preserve ties."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('t871stats', Path('scripts/t871/summary.py'))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_ridge_excludes_every_member_of_family():
    x = np.arange(12.).reshape(6, 2)
    y = np.array([3., 4., 0., 3., 2., 1.])
    fam = 'TTIIWR'
    a = mod.ridge(x, y, fam)
    y[:2] += 10.
    b = mod.ridge(x, y, fam)
    np.testing.assert_allclose(a[:2], b[:2])
    assert not np.allclose(a[2:], b[2:])


def test_rank_preserves_ties_and_paired_bootstrap():
    x = np.array([2,1,3,2])
    np.testing.assert_allclose(mod.rho(x, np.stack([x,-x])), [1.,-1.])


def test_scene_resampling_does_not_retrain():
    keys = ['T0','T1','I0','I1','W0','S']
    x = {k: dict(C=v, D=v*v, B=-v) for v,k in enumerate(keys)}
    y = np.arange(18.).reshape(3,6)
    draws = np.array([[1,1,1],[1,2,0]])
    a = mod.ranking(keys, x, y, y, draws)
    b = mod.ranking(keys, x, y, -y, draws)
    assert a['predicted'] == b['predicted']
    np.testing.assert_allclose(a['score']['rawC']['rho'], [1,1,1])
    np.testing.assert_allclose(b['score']['rawC']['rho'], [-1,-1,-1])
