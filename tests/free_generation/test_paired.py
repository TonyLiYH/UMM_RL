"""Test reporting code in the same standalone module environment as the analysis."""
import os
from pathlib import Path
import subprocess
import sys


def test_paired_counts_and_clustered_draws():
    code = """
from summary import *
ref = np.zeros((4,12,4),int)
ref[:,:,0]=1
val = ref.copy()
val[1,3,:2] = [0,1]
q = metrics(ref,val)
assert (q['origin'],q['right'],q['retained'],q['gained']) == (48,48,47,1)
x = np.zeros(12)
x[3]=1
out = contrast(np.full(12,4),x,np.array([[0,1,2,3,4,5],[1,1,1,1,1,1]]))
assert out['clusters'] == [0,1,0,0,0,0] and abs(out['pp']-100/48)<1e-10
assert contrast(x*0,x*0,np.array([[0,1,2,3,4,5]]))['pp'] is None
"""
    root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable,'-c',code],cwd=root,check=True,
                   env=dict(os.environ,PYTHONPATH=os.pathsep.join(['src','scripts/t870'])))
