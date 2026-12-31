"""Full, projected and residual sensitivity of shared text and image matrices."""
from __future__ import annotations

import os
import time
from pathlib import Path
import torch

from .cross import Basis, install, load_json, single, verify
from .channel_signal import trace,diagonal
from .measure import Projection, weight_id, write
from .native import Janus, Show, digest, inputs
from .photo_index import indexed
from .spans import compare_shared, verify_spans
from .text_image import janus_width, prepare_photo, score, words


def derivative(engine, family: str, batch: tuple, side: str, start: int, length: int,
               bases: dict) -> tuple[list, tuple, dict]:
    weights = tuple(b.p.layer.weight for b in bases.values())
    assert all(w.requires_grad and w.is_leaf and w.dtype==torch.float32 for w in weights)
    with torch.enable_grad():
        gates = {k:torch.zeros(b.p.bins,device=w.device,requires_grad=True)
                 for w,(k,b) in zip(weights,bases.items(),strict=True)}
        with install(bases,gates), trace(bases) as seen:
            loss = score(engine,family,side,batch)
        if side=='U':
            assert 0<start<length<=loss.numel() and torch.count_nonzero(loss[length:])==0
            loss = loss[:length]
        else:
            assert start==0 and loss.numel()==1
        value = loss[start:].sum()
        assert value.requires_grad and torch.isfinite(value)
        ys = tuple(seen[key][1] for key in bases)
        full = torch.autograd.grad(value, weights+tuple(gates.values())+ys)
        gradients = full[:2*len(weights)]
    parts = {key:diagonal(seen[key][0],full[2*len(weights)+n],gradients[n])
             for n,key in enumerate(bases)}
    assert all(w.grad is None for w in weights)
    return loss.detach().tolist(),gradients,parts


def measure(engine, family: str, side: str, data: dict, t: float, seed: int, lengths: list,
            start: int, width: int, bases: dict, flat: dict, gate: dict, row: int,
            repeats: int, spec: dict, config: dict, stats: dict) -> dict:
    if family=='show' and side=='G':
        generator = torch.Generator(device='cuda').manual_seed(seed)
        noise = torch.randn(data[0][0].shape,device='cuda',generator=generator)
        data = {k:(x,noise,y) for k,(x,_,y) in data.items()}
        assert torch.equal(data[0][1],data[1][1])
    cells = []
    worst_native = worst_replay = 0.
    for index,(i,j) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        batch = engine.batch(data,i,side,j,t)[0]
        if family=='show':
            batch[0]['t'] = torch.tensor([t],device='cuda',dtype=torch.float32)
            batch[0]['attention_mask'] = batch[0]['attention_mask'].float()
        if family=='janus' and side=='U':
            batch = janus_width(batch,width)
        native = float(single(engine,family,True,batch))
        values,grad,parts = derivative(engine,family,batch,side,start,lengths[i],bases)
        baseline = score(engine,family,side,batch)
        replay = baseline[:len(values)].tolist()
        assert len(grad)==4 and len(values)==len(replay)>0
        worst_native = max(worst_native,abs(sum(values)/len(values)-native))
        worst_replay = max(worst_replay,max(abs(a-b) for a,b in zip(values,replay,strict=True)))
        cells.append(values)
        # For each noise and time differentiate one target/condition combination.
        # Each matched endpoint enters X with weight 1/2. D is (X - mismatch)/2.
        matched = i==j
        for a,key in enumerate(bases):
            stats[key].add(row,matched,repeats,parts[key])
            y = grad[a].flatten()
            z = grad[a+len(bases)].double()
            if matched:
                flat[key][row].add_(y,alpha=.5/repeats)
                gate[key][row].add_(z,alpha=.5/repeats)
            coefficient = (.25 if matched else -.25)/repeats
            flat[key][row+2].add_(y,alpha=coefficient)
            gate[key][row+2].add_(z,alpha=coefficient)
        del grad
    prefix = compare_shared(cells,start) if side=='U' else 0.
    assert prefix < spec['prefix_tolerance']
    assert max(worst_native,worst_replay)<config['baseline_tolerance']
    return dict(side=side,t=t,seed=seed,lengths=lengths,start=start,base=cells,
                prefix=prefix,native=worst_native,replay=worst_replay)
