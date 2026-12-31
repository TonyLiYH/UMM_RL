"""Observe a linear layer's adjoint and its input-weighted diagonal on device."""
from contextlib import contextmanager
import numpy as np
import torch


@contextmanager
def trace(bases):
    seen,handles = {},[]
    def hook(key):
        def observe(module,args,y):
            assert key not in seen and y.requires_grad
            seen[key] = (args[0].detach(),y)
        return observe
    try:
        for key,b in bases.items():
            handles.append(b.p.layer.register_forward_hook(hook(key)))
        yield seen
        assert set(seen)==set(bases)
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def diagonal(x,delta,grad):
    assert x.shape[:-1]==delta.shape[:-1] and grad.shape==(delta.shape[-1],x.shape[-1])
    assert x.dtype==delta.dtype==grad.dtype==torch.float32
    x = x.reshape(-1,x.shape[-1])
    d = delta.reshape(-1,delta.shape[-1])
    err = (d.T@x-grad).norm()/grad.norm().clamp_min(1.e-8)
    squares = d.double().square()
    signal = squares.sum(0)
    weighted = x.double().square().sum(1)@squares
    return torch.stack([signal,weighted]),err


class Accumulator:
    def __init__(self,weight,count):
        self.data = torch.zeros(count,2,len(weight),device=weight.device,dtype=torch.float64)
        self.errors = []

    def add(self,row,matched,repeats,parts):
        diag,err = parts
        self.errors.append(err)
        if matched:
            self.data[row].add_(diag,alpha=(.5/repeats)**2)
        self.data[row+2].add_(diag,alpha=(.25/repeats)**2)

    def save(self,path,limit):
        data = self.data.cpu().numpy()
        err = torch.stack(self.errors).cpu().numpy()
        assert np.isfinite(data).all() and data.min()>=0 and (data.sum(-1)>0).all()
        assert np.isfinite(err).all()
        np.savez(path,signal=data[:,0],weighted=data[:,1],errors=err)
        print(path.name,len(err),'reconstruction',float(err.max()),flush=True)
        assert err.max()<=limit
