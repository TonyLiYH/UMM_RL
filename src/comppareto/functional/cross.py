"""T791 GPU worker. All job inputs are local and versions are pinned."""
from __future__ import annotations
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

import torch
import numpy as np

from .native import Janus, Show, digest
from .measure import Projection, weight_id, write
from .scenes import scene


def load_json(p: Path):
    return json.loads(p.read_text())


def verify(engine,family,cfg):
    path=Path(os.environ['MODEL_ROOT'])
    if family=='show':
        path=path/'hf_cache/hub/models--showlab--show-o2-1.5B/snapshots'/cfg[family]['revision']
    else:
        path=path/'assets/Janus-Pro-1B'
    source=torch.load(path/'pytorch_model.bin',map_location='cpu',weights_only=True)
    count=0
    for name,w in engine.model.named_parameters():
        assert torch.equal(source[name].to(w.dtype),w.detach().cpu()),name
        count+=1
    assert count>100
    return count


def split_jobs(cfg,part,shard,total):
    n=cfg['n']
    assert 0<=shard<total
    if part=='smoke':
        return [0,n,2*n]
    return [i for i in range(n*3) if i%total==shard]


@torch.no_grad()
def prepare(engine, family, row, cfg, fp):
    data={}
    images=row.pop('images')
    for j,(im,text) in enumerate(zip(images,row['labels'])):
        if family=='janus':
            v=engine.prepare(j,im,text)
            data[j]=tuple(x.float() if fp and isinstance(x,torch.Tensor) and x.is_floating_point() else x for x in v)
        else:
            pix=engine.transform(im,resolution=432)[None,:,None].cuda().float()
            x=engine.vae.sample(pix,deterministic=True).squeeze(2)
            assert tuple(x.shape)==(1,16,54,54)
            noise=torch.randn(x.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(row['seed']))
            data[j]=(x,noise,engine.tok(text,add_special_tokens=False).input_ids)
    if family=='show':
        assert torch.equal(data[0][1],data[1][1])
    lengths=[len(data[i][2]) if family=='show' else data[i][2].numel() for i in (0,1)]
    assert lengths[0]==lengths[1], (row,lengths)
    row['length']=lengths[0]
    return data


class Basis:
    def __init__(self,p):
        self.p=p
        self.norm=p.sigma.square().reshape(p.bins,-1).sum(1).sqrt()
        assert min(p.gaps)>1.e-6
        self.calls=0

    def meta(self):
        return dict(hash=self.p.weight_hash,norm=self.norm.tolist(),gaps=self.p.gaps,shape=list(self.p.layer.weight.shape))

    def hook(self,gate,loc=None):
        p=self.p
        coeff=(gate/self.norm.float()).repeat_interleave(p.rank)
        def edit(m,args,y):
            self.calls+=1
            with torch.autocast('cuda',enabled=False):
                x=args[0].float()
                proj=(x@p.layer.weight.detach().float().T)@p.left
                delta=(proj*coeff)@p.left.T
                if loc is not None:
                    mask=torch.zeros_like(delta[...,:1])
                    mask[:,loc]=1.
                    delta=delta*mask
                return (y.float()-delta).to(y.dtype)
        return edit


@contextmanager
def install(bases,gates,loc=None):
    handles=[]
    try:
        for k,gate in gates.items():
            p=bases[k]
            p.calls=0
            handles.append(p.p.layer.register_forward_hook(p.hook(gate,loc)))
        yield
        assert all(bases[k].calls==1 for k in gates)
    finally:
        for handle in handles:
            handle.remove()


def single(engine,family,fp,b):
    if family=='show' and fp:
        args,side,loc=b
        args['t']=args['t'].float()
        args['attention_mask']=args['attention_mask'].float()
        return engine.model(**args)[1].float()
    return engine.score(b)[0]


@torch.no_grad()
def apply_design(root,env,meta,bases,r,score,cells):
    design_path=Path('configs/condition/directions.json')
    plan=load_json(design_path)[meta['family']]
    r['design_hash']=digest(design_path)
    r['edits']={}
    for matrix,setting in plan.items():
        assert meta['basis'][matrix]['hash']==setting['sha']
        output=r['edits'][matrix]={}
        for target,vector in setting['directions'].items():
            w=torch.tensor(vector,device='cuda',dtype=torch.float32)
            assert abs(float(w.norm())-setting['radius'])<1.e-5
            assert float((w/bases[matrix].norm).abs().max())<=.500001
            doses=(1.,.5) if target in ('UC','UD','GC','GD') else (1.,)
            for scale in doses:
                key=target if scale==1. else target+'_half'
                output[key]=[[float(score(a,b,{matrix:sign*scale*w})) for a,b in cells] for sign in (1,-1)]


def run():
    t0=time.monotonic()
    root=Path(os.environ['RUN_DIR'])
    cfg=load_json(Path('configs/condition/pairs.json'))
    env=os.environ
    family,part,precision=env['FAMILY'],env['PHASE'],env['PRECISION']
    shard,total=map(int,[env['SHARD'],env['TOTAL']])
    fp=precision=='fp32'
    split='A' if part in ('smoke','A') else 'B'
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(cfg['seed'])
    engine=(Janus if family=='janus' else Show)(cfg)
    check=verify(engine,family,cfg)
    print('verified',family,check,flush=True)
    if fp:
        if family=='show':
            engine.model.float()
        else:
            engine.lm.model.layers.float()
            engine.lm.model.norm.float()
            engine.lm.lm_head.float()
            engine.model.gen_head.float()
    layer=cfg[family]['layers'][1]
    block=engine.layers[layer]
    bases={k:Basis(Projection(m,k,cfg,h)) for k,m,h in [
        ('o',block.self_attn.o_proj,cfg[family]['heads']),('down',block.mlp.down_proj,0)]}
    meta=dict(revision=env['REV'],family=family,precision=precision,phase=part,shard=shard,total=total,
              torch=torch.__version__,python=sys.version,verified=check,device=env['DEVICE_ID'],
              gpu=torch.cuda.get_device_name(),basis={k:v.meta() for k,v in bases.items()},
              seed=cfg['seed'],native=env['NATIVE_ID'],config=digest(Path('configs/condition/pairs.json')))
    write(root,'meta.json',meta)
    lock=load_json(Path('configs/condition/scenes.json'))
    indices=split_jobs(cfg,part,shard,total)
    results=[]
    for i in indices:
        row=scene(i,split,cfg)
        data=prepare(engine,family,row,cfg,fp)
        frozen=lock[i+(48 if split=='B' else 0)]
        assert all(row[k]==v for k,v in frozen.items())
        for side in 'UG':
            def batch(i,j):
                return engine.batch(data,i,side,j,cfg['t'])
            def score(i,j,changes=None):
                b,roles=batch(i,j)
                with install(bases,changes or {}):
                    loss=single(engine,family,fp,b)
                assert torch.isfinite(loss)
                return loss
            if not results:
                with torch.no_grad():
                    ref=float(score(0,0))
                    repeat=float(score(0,0))
                    zero={k:torch.zeros(cfg['bins'],device='cuda') for k in bases}
                    z=float(score(0,0,zero))
                    zero['o'][0]=float(bases['o'].norm[0])*.2
                    changed=float(score(0,0,zero))
                    recovered=float(score(0,0))
                    print('check',side,ref,repeat,z,changed,recovered,flush=True)
                    assert max(abs(ref-v) for v in (z,recovered))<=max(1.e-5,2*abs(ref-repeat))
                    assert abs(changed-ref)>0
                    row['e0_'+side]=[ref,repeat,z,changed,recovered]
            cells=[(0,0),(0,1),(1,0),(1,1)]
            r=row[side]=dict(base=[],grads={k:[] for k in bases})
            for a,b in cells:
                gates={k:torch.zeros(cfg['bins'],device='cuda',requires_grad=True) for k in bases}
                value=score(a,b,gates)
                r['base'].append(float(value.detach()))
                g=torch.autograd.grad(value,tuple(gates.values()))
                for key,v in zip(gates,g):
                    assert torch.isfinite(v).all() and v.norm()>0
                    r['grads'][key].append(v.tolist())
            if part=='smoke':
                # Both the gate sign and the scale are checked against an actual central difference.
                v=torch.zeros(cfg['bins'],device='cuda')
                v[0]=float(bases['o'].norm[0])*.001
                with torch.no_grad():
                    x,y=[float(score(0,0,{'o':sign*v})) for sign in (1,-1)]
                r['fd']=[(x-y)/2,float(v[0])*r['grads']['o'][0][0]]
            if part=='B':
                apply_design(root,env,meta,bases,r,score,cells)
            with torch.no_grad():
                err=abs(float(score(0,0))-r['base'][0])
            assert err<=1.e-5,err
            r['restored']=err
        write(root,f'pair-{i:03d}.json',row)
        results.append(i)
        print('pair',i,row['kind'],row['length'],*[round(sum(v if j in (1,2) else -v for j,v in enumerate(row[s]['base']))/2,7) for s in 'UG'],flush=True)
    for v in bases.values():
        assert weight_id(v.p.layer.weight)==v.p.weight_hash
    torch.cuda.synchronize()
    write(root,'done.json',dict(indices=results,weight_hash=True,seconds=time.monotonic()-t0,
                                peak=torch.cuda.max_memory_allocated()))
    print('DONE',results,flush=True)


if __name__=='__main__':
    run()
