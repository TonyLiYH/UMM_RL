"""T867 cross-fitted PCA, orthogonal lesions and rank-limited preservation."""
from __future__ import annotations
import os
import time
from pathlib import Path
import numpy as np
import torch
from .cross import load_json, verify
from .joint_ops import principal, draw
from .measure import write, weight_id
from .native import Janus, Show, digest, inputs
from .photo_index import indexed
from .matrix_gradients import layout_for
from .text_image import prepare_photo, janus_width, score


def samples(engine, family: str, spec: dict, photos: list, indices: list, layout: dict):
    """Reproduce T821's two photo endpoints and all paired time/noise settings."""
    skip = len(layout['C']['prefix'])
    width = max(map(len, layout['C']['tokens']))
    for i in indices:
        pair, seed = spec['pairs'][i], spec['seed'] + i
        assert pair == [2*i, 2*i+1]
        items = [(j, im, spec['stems']['C']+' '+spec['labels'][j], sha)
                 for j, im, _, sha in (photos[j] for j in pair)]
        data, lengths = prepare_photo(engine, family, items, seed)
        for k,j in enumerate(pair):
            words = data[k][2]
            assert (words[0].tolist() if family=='janus' else words) == layout['C']['tokens'][j]
        times = [(spec['middle'], seed)] if family=='janus' else [
            (t,seed+o) for o in spec['offsets'] for t in spec['grid']]
        for task,side,settings in [('T','U',[(1.,seed)]), ('I','G',times)]:
            for t,s in settings:
                if family=='show' and side=='G':
                    noise=torch.randn(data[0][0].shape, device='cuda',
                                      generator=torch.Generator(device='cuda').manual_seed(s))
                    data={k:(x,noise,y) for k,(x,_,y) in data.items()}
                for j in (0,1):
                    batch,roles=engine.batch(data,j,side,j,t)
                    if family=='show':
                        batch[0]['t']=torch.tensor([t],device='cuda',dtype=torch.float32)
                        batch[0]['attention_mask']=batch[0]['attention_mask'].float()
                    elif side=='U':
                        batch=janus_width(batch,width)
                    yield (i,task,side,batch,roles[side],skip if side=='U' else 0,
                           lengths[j] if side=='U' else 1,len(settings))


def evaluate(engine, family: str, record: tuple) -> float:
    _,_,side,batch,_,start,stop,_=record
    z=score(engine,family,side,batch)[start:stop]
    assert len(z)==stop-start>0 and torch.isfinite(z).all()
    return float(z.double().mean())


def fit(root: Path, layers: dict, stream, engine, family: str, conf: dict, seed: int, ref: dict):
    second,seen,baseline={},{},{}
    def observe(key):
        def hook(mod,args,y):
            assert key not in seen
            seen[key]=args[0].detach()
        return hook
    handles=[layer.register_forward_hook(observe(key)) for key,layer in layers.items()]
    try:
        for row in stream:
            i,t,_,_,pos,start,_,repeats=row
            seen.clear()
            baseline.setdefault(str(i)+t,[]).append(evaluate(engine,family,row))
            assert set(seen)==set(layers)
            for key,x in seen.items():
                a=x[0,pos][start:]
                assert len(a) and a.dtype==torch.float32
                k=(key,i%2,t)
                if k not in second:
                    second[k]=a.new_zeros(a.size(1),a.size(1))
                second[k].addmm_(a.T,a,alpha=.5/(repeats*len(a)*8))
    finally:
        for handle in handles:
            handle.remove()
    write(root,'baseline.json',baseline)
    for k,a in second.items():
        second[k]=.5*(a+a.T)
    meta,axes={},{}
    for site,layer in layers.items():
        w=layer.weight
        for h in (0,1):
            label=site+str(h)
            for t in 'TI':
                a=second[site,h,t]
                vals,v=principal(a,seed)
                z=v[:,:16]
                residual=float((a@z-z*vals[:16]).norm()/vals[:16].norm())
                assert residual<=.05 and vals[15]>vals[0]*1.e-6
                axes[label+t]=v[:,:32].contiguous()
                meta[label+t]=dict(residual=residual,eig_ratio=float(vals[15]/vals[0]),
                                   basis_hash=weight_id(axes[label+t]))
            for j,s in enumerate(conf['random_seeds']):
                r=torch.linalg.qr(draw(a,32,s))[0]
                axes[label+'R'+str(j)]=r[:,:16].contiguous()
            for t in 'TI':
                a=second[site,h,t]
                b=second[site,1-h,t]
                coverage,rms={},{}
                for name in ['T','I','R0','R1','R2']:
                    v=axes[label+name]
                    for n in (conf['ranks'] if name in 'TI' else [16]):
                        z=v[:,:n]
                        coverage[name+str(n)]=float(((b@z)*z).sum()/b.trace())
                    z=v[:,:16]
                    g=w@z
                    rms[name]=float(((z.T@(a@z))*(g.T@g)).sum().sqrt())
                err=max(abs(coverage[s+'16']-target) for s,target in zip(
                    [t,'I' if t=='T' else 'T'],ref[label+t],strict=True))
                meta[label+t].update(coverage=coverage,rms=rms,ref_error=err)
                write(root,'fit.json',meta)
                assert err<=conf['coverage_atol'],(label,t,err)
    np.savez(root/'axes.npz',**{k:v.cpu().numpy() for k,v in axes.items()})
    write(root,'fit.json',meta)
    return axes,meta,baseline


def conditions(w: torch.Tensor, label: str, axes: dict, meta: dict, conf: dict):
    """Return lazy recipes to keep the high-dimensional down projection bounded."""
    names=['T','I','R0','R1','R2']
    norms={n:float((w@axes[label+n][:,:16]).double().norm()) for n in names}
    assert min(norms.values())>0
    yield 'sham','T',16,'subtract',0.
    for j,f in enumerate(conf['radii']):
        for n in names:
            yield 'dose'+str(j)+'_'+n,n,16,'subtract',f*min(norms.values())/norms[n]
    for target in 'TI':
        rms=meta[label+target]['rms']
        for n in 'TI':
            yield 'rms'+target+'_'+n,n,16,'subtract',.25*min(rms['T'],rms['I'])/rms[n]
    for n in names:
        yield 'drop_'+n,n,16,'subtract',1.
        for rank in (conf['ranks'] if n in 'TI' else [16]):
            yield 'keep'+str(rank)+'_'+n,n,rank,'keep',1.
    yield 'zero','T',16,'zero',0.


def probe(root: Path, label: str, layer, axes: dict, meta: dict, baseline: dict,
          records: list, engine, family: str, conf: dict, pilot: bool):
    w=layer.weight
    original=w.detach().clone()
    def read():
        d={}
        for row in records:
            d.setdefault(str(row[0])+row[1],[]).append(evaluate(engine,family,row))
        return d
    def replay(d):
        e=max(abs(x-y) for k,values in d.items() for x,y in zip(values,baseline[k],strict=True))
        assert e<=conf['replay'],e
        return e
    before=read()
    first=replay(before)
    results={}
    doses={}
    for arm,n,r,mode,alpha in conditions(original,label,axes,meta,conf):
        if pilot and arm not in ('sham','dose0_T','dose0_I','keep16_T','zero'):
            continue
        v=axes[label+n][:,:r]
        part=(original@v)@v.T
        ideal=alpha*float(part.double().norm())
        try:
            if mode=='zero':
                w.zero_()
            elif mode=='keep':
                w.copy_(part)
            else:
                w.copy_(original-alpha*part)
            actual=float((w-original).double().norm())
            if mode=='subtract':
                assert abs(actual-ideal)<=conf['dose_rtol']*ideal
            if arm.startswith('dose'):
                doses.setdefault(arm.split('_')[0],[]).append(actual)
            values=read()
            results[arm]=dict(loss=values,alpha=alpha,norm=actual)
            if arm=='sham':
                first=max(first,replay(values))
        finally:
            w.copy_(original)
            assert torch.equal(w,original)
        print(label,arm,'restored',round(time.monotonic(),1),flush=True)
    assert all(max(v)/min(v)<=1+conf['dose_rtol'] for v in doses.values())
    last=replay(read())
    assert weight_id(w)==weight_id(original)
    write(root,label+'.json',dict(arms=results,base=before,zero_error=first,
                                  replay_error=last,restored=True))


@torch.no_grad()
def main() -> None:
    env=os.environ
    t0=time.monotonic()
    family,check=env['FAMILY'],env['PHASE']=='check'
    shard,total=int(env['SHARD']),int(env['TOTAL'])
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert 0<=shard<total and total==(1 if check else 4)
    root,cfg=Path(env['RUN_DIR']),Path('configs/condition')
    pilot=load_json(cfg/'pilot.json')
    spec=load_json(cfg/'fact-transfer.json')
    conf=load_json(cfg/'coverage.json')
    origin=load_json(cfg/'full-spectrum.json')
    assert digest(cfg/'fact-transfer.json')==origin['source_config']
    photos=indexed(inputs(pilot),Path(env['DATA_ROOT']),digest,pilot['png_list_sha256'])
    torch.manual_seed(spec['seed'])
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    engine=(Janus if family=='janus' else Show)(pilot)
    count=verify(engine,family,pilot)
    if family=='show':
        engine.model.float()
    else:
        engine.lm.model.layers.float()
        engine.lm.model.norm.float()
        engine.lm.lm_head.float()
        engine.model.gen_head.float()
    depth=pilot[family]['layers'][1]
    layer=engine.layers[depth]
    layers={'o':layer.self_attn.o_proj,'down':layer.mlp.down_proj}
    hashes={k:weight_id(m.weight) for k,m in layers.items()}
    for k,m in layers.items():
        assert m.bias is None and hashes[k]==origin['families'][family][k]['sha']
    layout=layout_for(engine,family,spec)
    write(root,'meta.json',dict(family=family,phase=env['PHASE'],revision=env['REV'],
          shard=shard,total=total,layer=depth,torch=torch.__version__,native=env['NATIVE_ID'],
          verified=count,device=env['DEVICE_ID'],hashes={p.name:digest(p) for p in cfg.glob('*.json')},
          model=pilot[family],photos=pilot['png_list_sha256'],weights=hashes))
    if check:
        ref=load_json(cfg/'coverage-reference.json')[family]
        axes,meta,baseline=fit(root,layers,samples(engine,family,spec,photos,list(range(16)),layout),
                               engine,family,conf,load_json(cfg/'joint-map.json')['seed'],ref)
        write(root,'locked.json',{k:digest(root/k) for k in ('baseline.json','fit.json','axes.npz')})
    else:
        source=root.parent/env['FIT_JOB']
        assert load_json(source/'done.json')['weight_hash']
        lock=load_json(source/'locked.json')
        assert digest(source/'locked.json')==env['FIT_SHA']
        assert all(digest(source/k)==v for k,v in lock.items())
        meta=load_json(source/'fit.json')
        baseline=load_json(source/'baseline.json')
        with np.load(source/'axes.npz',allow_pickle=False) as z:
            axes={k:torch.from_numpy(z[k]).cuda() for k in z.files}
        for k in meta:
            assert weight_id(axes[k])==meta[k]['basis_hash']
        write(root,'source.json',dict(fit=source.name,sha=env['FIT_SHA']))
    h=shard%2
    site=['o','down'][shard//2]
    ids=[1] if check else list(range(1-h,16,2))
    records=list(samples(engine,family,spec,photos,ids,layout))
    probe(root,site+str(h),layers[site],axes,meta,baseline,records,engine,family,conf,check)
    assert hashes=={k:weight_id(m.weight) for k,m in layers.items()}
    torch.cuda.synchronize()
    write(root,'done.json',dict(indices=ids,weight_hash=True,seconds=time.monotonic()-t0,
          peak=torch.cuda.max_memory_allocated(),capacity=torch.cuda.get_device_properties(0).total_memory))
    print('DONE',ids,flush=True)


if __name__=='__main__':
    main()
