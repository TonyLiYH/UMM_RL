"""Paired frozen-weight measurements. All interventions are temporary output hooks."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch


def weight_id(w: torch.Tensor) -> str:
    return hashlib.sha256(w.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def write(root: Path, name: str, value: Any) -> None:
    (root/name).write_text(json.dumps(value, indent=1, allow_nan=False)+'\n')


def vector(score: tuple) -> torch.Tensor:
    loss,out = score
    return torch.cat((loss.detach().float().reshape(1),out.detach().float().flatten()))


class Projection:
    def __init__(self, layer: Any, name: str, cfg: dict, heads: int) -> None:
        assert layer.bias is None
        self.layer = layer
        self.name = name
        self.bins = cfg['bins']
        self.heads = heads
        self.weight_hash = weight_id(layer.weight)
        w = layer.weight.detach().double()
        vals,vecs = torch.linalg.eigh(w@w.T)
        self.d = w.size(0)
        assert self.d % self.bins == 0
        self.rank = self.d//self.bins
        self.sigma = vals.flip(0).clamp_min(0).sqrt()
        self.left = vecs.flip(1).float().contiguous()
        self.null = torch.linalg.qr(torch.randn_like(self.left))[0]
        gap = (self.sigma[:-1]-self.sigma[1:])/self.sigma[:-1].clamp_min(1.e-12)
        self.gaps = gap[self.rank-1::self.rank].tolist()
        self.calls = 0
        self.energy_error = 0.
        self.changed = 0.
        self.records = {}
        self.samples = {}
        self.select = {}

    def observe(self, _m: Any, args: tuple, _z: torch.Tensor) -> None:
        self.calls += 1
        # Show-o2 wraps its model call in BF16 autocast, including forward hooks.
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            x = args[0].detach().reshape(-1,self.layer.in_features).float()
            y = x @ self.layer.weight.detach().float().T
            # Accumulate raw squared energies before normalizing over images.
            groups = (y@self.left).square().reshape(len(y),self.bins,-1).sum(-1)
            null = (y@self.null).square().reshape(len(y),self.bins,-1).sum(-1)
            den = y.square().sum(1)
            for role,sl in self.roles.items():
                assert 0 <= sl.start < sl.stop <= len(y)
                total = den[sl].mean()
                e = groups[sl].mean(0)
                error = float((e.sum()-total).abs()/total)
                assert np.isfinite(error) and float(total)>0
                self.energy_error = max(self.energy_error,error)
                item = {'spec':e,'random':null[sl].mean(0),'norm':total}
                if role in ('U','G'):
                    seg = x[sl]
                    m = seg.square().mean(0)
                    if self.heads:
                        m = m.reshape(self.heads,-1).sum(1)
                    item['units'] = m
                    # Store 8 equally spaced positions only, for equal-scene SVD.
                    positions = torch.linspace(0,len(seg)-1,8,device=x.device).round().long()
                    item['sub'] = seg[positions]
                for key,value in item.items():
                    self.records.setdefault(f'{role}_{key}',[]).append(value)

    def perturb(self, cols: torch.Tensor, alpha: float) -> Any:
        u = self.left[:,cols]
        @torch.autocast("cuda", enabled=False)
        def subtract(_m: Any, args: tuple, out: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            x = args[0].float()
            change = ((x @ self.layer.weight.detach().float().T) @ u) @ u.T
            z = (out.float()-alpha*change).to(out.dtype)
            self.changed = float((z.float()-out.float()).abs().max())
            return z
        return subtract

    def lock(self, cfg: dict) -> dict:
        assert len(self.records['U_spec']) == len(cfg['A'])
        def share(role: str) -> torch.Tensor:
            e = torch.stack(self.records[role+'_spec']).double().mean(0)
            return e/e.sum()
        diff = share('U')-share('G')
        top,low = int(diff.argmax()),int(diff.argmin())
        assert diff[top] > 0 and diff[low] < 0
        status = {'U':top,'G':low,'A_delta':diff.tolist(),'gaps':self.gaps}
        for j in [top,low]:
            if any(self.gaps[i] <= cfg['boundary'] for i in (j-1,j) if 0<=i<len(self.gaps)):
                return dict(status,skip='near tie at selection boundary')
        order = torch.arange(self.d, device=self.left.device).reshape(self.bins,self.rank)
        columns = {'U':order[top], 'G':order[low]}
        for r in range(cfg['random_groups']):
            columns['R'+str(r)] = torch.randperm(self.d,device=order.device)[:self.rank]
        norms = {k:float(self.sigma[v].norm()) for k,v in columns.items()}
        radius = min(norms.values())*cfg['radius_fraction']
        assert radius > 0
        self.select = {k:(v,radius/norms[k]) for k,v in columns.items()}
        return dict(status,radius=radius,groups={k:dict(indices=v.tolist(),fro=norms[k],alpha=a)
                                                for k,(v,a) in self.select.items()})


@contextmanager
def hooks(points: list, roles: dict, intervention: tuple | None = None) -> Iterator:
    handles = []
    try:
        for p in points:
            p.calls = 0
            p.roles = roles
            fn = p.observe if intervention is None else p.perturb(*intervention)
            handles.append(p.layer.register_forward_hook(fn))
        yield
        assert all(p.calls==1 for p in points), [(p.name,p.calls) for p in points]
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def check(engine: Any, pair: dict, points: list, active: list, cfg: dict) -> dict:
    result = {}
    for side in ('U','G'):
        b,roles = engine.batch(pair,0,side,0,0.5)
        def read() -> torch.Tensor:
            v = vector(engine.score(b))
            assert v.isfinite().all()
            return v
        base = read()
        def deviation(v: torch.Tensor) -> float:
            return float((v-base).abs().max())
        repeat = deviation(read())
        with hooks(points,roles):
            recorded = deviation(read())
        for p in points:
            p.records.clear()
        changes = {}
        for p in active:
            cols = torch.arange(p.rank,device=p.left.device)
            with hooks([p],roles,(cols,0.)):
                zero = deviation(read())
            with hooks([p],roles,(cols,0.5)):
                nonzero = deviation(read())
            recovery = deviation(read())
            changes[p.name] = dict(zero=zero,local_change=p.changed,changed=nonzero,recovery=recovery)
            assert p.changed > 0 and max(zero,recovery,recorded)<=max(1e-5,2*repeat),changes
        result[side] = dict(loss=float(base[0]),repeat=repeat,read_hook=recorded,interventions=changes)
    for p in points:
        unchanged = weight_id(p.layer.weight)==p.weight_hash
        print('E0 check',p.name,unchanged,p.energy_error,flush=True)
        assert unchanged and p.energy_error<=cfg['closure'], (p.name,unchanged,p.energy_error)
    return result


def gradients(engine: Any, data: dict, idx: int, active: list) -> dict:
    params = [p.layer.weight for p in active]
    try:
        for w in params:
            w.requires_grad_(True)
        by_task = {}
        with torch.enable_grad():
            for side in ('U','G'):
                b,_ = engine.batch(data,idx,side,idx,0.5)
                loss,_ = engine.score(b)
                by_task[side] = torch.autograd.grad(loss,params)
        result = {}
        for i,p in enumerate(active):
            a,b = [by_task[s][i].float() for s in ('U','G')]
            assert a.isfinite().all() and b.isfinite().all() and a.norm()>0 and b.norm()>0
            item = dict(cosine=float((a*b).sum()/(a.norm()*b.norm())))
            for s,g in [('U',a),('G',b)]:
                e = (p.left.T@g).square().reshape(p.bins,-1).sum(1)
                item[s] = (e/e.sum()).tolist()
                item[s+'_norm'] = float(g.norm())
                if s not in p.samples:
                    p.samples[s] = torch.zeros_like(g)
                p.samples[s].addcmul_(g,g)
            result[p.name] = item
        return result
    finally:
        for w in params:
            w.requires_grad_(False)


def grad_overlap(p: Projection) -> float:
    masks = []
    for side in ('U','G'):
        g = p.samples[side].flatten()
        mask = torch.zeros_like(g,dtype=torch.bool)
        mask[torch.topk(g,len(g)//10,sorted=False).indices]=True
        masks.append(mask)
    a,b = masks
    p.samples.clear()
    return float((a&b).sum()/(a|b).sum())


@torch.no_grad()
def measure(engine: Any, contents: list, cfg: dict, family: str, root: Path) -> None:
    points = []
    layers = cfg[family]['layers']
    for layer in layers:
        block = engine.layers[layer]
        for kind,m in [('o', block.self_attn.o_proj), ('down',block.mlp.down_proj)]:
            p = Projection(m, f'L{layer}_{kind}',cfg,cfg[family]['heads'] if kind=='o' else 0)
            points.append(p)
            print('basis',p.name,list(m.weight.shape),min(p.gaps),flush=True)
    active = points[2:4]
    data = {0:engine.prepare(0,*contents[0])}
    e0 = check(engine,data,points,active,cfg)
    write(root,'e0.json',e0)
    print('E0 OK',e0)
    # Keep native inputs only on this worker; snapshots contain aggregates.
    baseline, intervention, grad = {},{},{}
    for split in ('A','B'):
        ids = cfg[split]
        for idx in ids:
            if idx not in data:
                data[idx] = engine.prepare(idx,*contents[idx])
        for j,idx in enumerate(ids):
            row = {}
            for side in ('U','G'):
                b,roles = engine.batch(data,idx,side,idx,0.5)
                with hooks(points,roles):
                    loss,_ = engine.score(b)
                row[side]=float(loss)
                row[side+'_len'] = roles[side].stop-roles[side].start
                other = ids[(j+1)%len(ids)]
                mismatch,_ = engine.batch(data,idx,side,other,0.5)
                row[side+'_wrong'] = float(engine.score(mismatch)[0])
                row['other']=other
                if side=='G' and family=='show':
                    for role,t in zip(['early','late'],cfg['flow_t'][::2]):
                        stage,ms = engine.batch(data,idx,side,idx,t)
                        with hooks(points,{role:ms['G']}):
                            row[role]=float(engine.score(stage)[0])
            assert all(np.isfinite(v) for v in row.values())
            grad[idx] = gradients(engine,data,idx,active)
            baseline[idx] = row
            if j%4==0:
                print(split,idx,row,flush=True)
        if split=='A':
            torch.manual_seed(cfg['seed']+101)
            locked = {p.name:p.lock(cfg) for p in active}
            write(root,'lock-A.json',locked)
            print('locked',[(k,v['U'],v['G']) for k,v in locked.items()])
        for p in points:
            assert p.energy_error <= cfg['closure']
        write(root,'baseline-'+split+'.json',baseline)
        write(root,'grad-'+split+'.json',dict(per_pair=grad,overlap={p.name:grad_overlap(p) for p in active}))
        grad = {}
    for p in points:
        arrays = {k:torch.stack(v).cpu().numpy() for k,v in p.records.items()}
        assert all(np.isfinite(v).all() for v in arrays.values())
        np.savez(root/(p.name+'.npz'),sigma=p.sigma.cpu().numpy(),**arrays)
    print('E1 OK')
    for p in active:
        intervention[p.name] = {}
        for key,(cols,alpha) in p.select.items():
            for dose in [None]+(cfg['doses'] if key in ('U','G') else []):
                name = key+('_match' if dose is None else '_'+str(dose))
                results = {}
                for idx in cfg['B']:
                    one = {}
                    for side in ('U','G'):
                        b,roles = engine.batch(data,idx,side,idx,0.5)
                        with hooks([p],roles,(cols,alpha if dose is None else dose)):
                            one[side] = float(engine.score(b)[0])
                        assert np.isfinite(one[side])
                    results[idx]=one
                intervention[p.name][name]=results
                print('E2',p.name,name,flush=True)
            write(root,p.name+'-'+key+'.json',intervention[p.name])
    restore = {}
    for side in ('U','G'):
        b,_ = engine.batch(data,0,side,0,0.5)
        restore[side] = abs(float(engine.score(b)[0])-e0[side]['loss'])
        assert restore[side] <= max(1.e-5,2*e0[side]['repeat'])
    modules = {}
    for p in points:
        assert weight_id(p.layer.weight)==p.weight_hash
        modules[p.name] = dict(shape=list(p.layer.weight.shape),sha256=p.weight_hash,
                               closure_max=p.energy_error,min_boundary_gap=min(p.gaps))
    write(root,'intervention.json',intervention)
    write(root,'checks.json',dict(modules=modules,loss_restored=restore,weight_hash_restored=True))
