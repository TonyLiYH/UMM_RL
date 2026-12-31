"""Independent teacher-forced check of Janus top-1 decisions under T867 weight edits."""
from __future__ import annotations
import os
from pathlib import Path
import time
import numpy as np
import torch

from .coverage_probe import samples, conditions, evaluate
from .measure import weight_id, write
from .native import Janus, digest, inputs
from .photo_index import indexed
from .cross import load_json, verify
from .matrix_gradients import layout_for


def decisions(engine, row: tuple) -> tuple:
    _,task,_,batch,_,start,stop,_=row
    _,target,_=batch
    head=engine.lm.lm_head if task=='T' else engine.model.gen_head
    seen=[]
    handle=head.register_forward_hook(lambda m,a,y: seen.append(y.detach()))
    try:
        loss=evaluate(engine,'janus',row)
    finally:
        handle.remove()
    assert len(seen)==1 and seen[0].shape[0]==1
    sl=slice(start,stop) if task=='T' else slice(None)
    labels=target[0,sl]
    logits=seen[0][0,sl,:]
    assert len(labels)==len(logits)>0 and (labels>=0).all()
    assert len(labels)==(stop-start if task=='T' else 576)
    lp=torch.log_softmax(logits.double(),-1)
    error=abs(float(-lp.gather(1,labels[:,None]).mean())-loss)
    assert error<1.e-5, error
    return labels,lp,loss


def effect(ref: tuple, new: tuple) -> dict:
    labels,p,_=ref
    truth,q,loss=new
    assert torch.equal(labels,truth) and p.shape==q.shape
    old,pred=p.argmax(-1),q.argmax(-1)
    a,b=old==labels,pred==labels
    kl=(p.exp()*(p-q)).sum(-1).mean()
    assert torch.isfinite(kl) and kl>=-1.e-10
    return dict(n=len(a),correct=int(a.sum()),lost=int((a&~b).sum()),gained=int((b&~a).sum()),
                flips=int((old!=pred).sum()),kl=float(kl),loss=loss)


@torch.no_grad()
def main() -> None:
    t0=time.monotonic()
    env=os.environ
    root,cfg=Path(env['RUN_DIR']),Path('configs/condition')
    conf=load_json(cfg/'coverage.json')
    checks=load_json(cfg/'decisions.json')
    pilot,spec=load_json(cfg/'pilot.json'),load_json(cfg/'fact-transfer.json')
    phase=env['PHASE']
    shard,total=int(env['SHARD']),int(env['TOTAL'])
    check=phase=='check'
    assert env['FAMILY']=='janus' and torch.cuda.is_available() and torch.cuda.device_count()==1
    assert 0<=shard<total and total==(1 if check else 4)
    h=shard%2
    site=['o','down'][shard//2]
    label=site+str(h)
    source=root.parent.parent/checks['run']
    fit=source/checks['fit']
    source_run=fit if check else source/f't867_janus_test_fp32_{shard}of4_a1'
    assert load_json(source_run/'done.json')['weight_hash']
    ref_meta=load_json(source_run/'meta.json')
    assert ref_meta['revision']==checks['source_revision']
    reference=load_json(source_run/(label+'.json'))
    assert reference['restored'] and digest(fit/'locked.json')==checks['fit_lock']
    for k,v in load_json(fit/'locked.json').items():
        assert digest(fit/k)==v
    for name,v in ref_meta['hashes'].items():
        assert digest(cfg/name)==v
    torch.manual_seed(spec['seed'])
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    photos=indexed(inputs(pilot),Path(env['DATA_ROOT']),digest,pilot['png_list_sha256'])
    engine=Janus(pilot)
    count=verify(engine,'janus',pilot)
    engine.lm.model.layers.float()
    engine.lm.model.norm.float()
    engine.lm.lm_head.float()
    engine.model.gen_head.float()
    layer=engine.layers[pilot['janus']['layers'][1]]
    w=(layer.self_attn.o_proj if site=='o' else layer.mlp.down_proj).weight
    assert weight_id(w)==ref_meta['weights'][site]
    write(root,'meta.json',dict(family='janus',phase=phase,revision=env['REV'],shard=shard,total=total,
          torch=torch.__version__,native=env['NATIVE_ID'],verified=count,device=env['DEVICE_ID'],
          hashes={p.name:digest(p) for p in cfg.glob('*.json')},model=pilot['janus'],photos=pilot['png_list_sha256'],
          source=source_run.name,reference=digest(source_run/(label+'.json')),label=label))
    ids=[1] if check else list(range(1-h,16,2))
    rows=list(samples(engine,'janus',spec,photos,ids,layout_for(engine,'janus',spec)))
    ref=[decisions(engine,row) for row in rows]
    errors=[]
    for j,(row,record) in enumerate(zip(rows,ref,strict=True)):
        errors.append(abs(reference['base'][str(row[0])+row[1]][j%2]-record[2]))
    with np.load(fit/'axes.npz',allow_pickle=False) as z:
        axes={k:torch.from_numpy(z[k]).cuda() for k in z.files}
    original=w.detach().clone()
    results={}
    for key,n,rank,mode,alpha in conditions(original,label,axes,load_json(fit/'fit.json'),conf):
        if key not in reference['arms']:
            assert check
            continue
        arm=reference['arms'][key]
        assert abs(arm['alpha']-alpha)<1.e-6
        v=axes[label+n][:,:rank]
        part=(original@v)@v.T
        try:
            if mode=='zero':
                w.zero_()
            elif mode=='keep':
                w.copy_(part)
            else:
                w.copy_(original-alpha*part)
            assert abs(float((original-w).double().norm())-arm['norm'])<=1.e-5
            group={}
            for j,row in enumerate(rows):
                val=effect(ref[j],decisions(engine,row))
                k=str(row[0])+row[1]
                group.setdefault(k,[]).append(val)
                errors.append(abs(val['loss']-arm['loss'][k][j%2]))
                if key=='sham':
                    assert not val['lost']+val['gained']+val['flips'] and abs(val['kl'])<1.e-10
            results[key]=group
        finally:
            w.copy_(original)
            assert torch.equal(w,original)
        print(label,key,'replay',max(errors),flush=True)
        assert max(errors)<=checks['atol']
    assert set(results)==set(reference['arms'])
    for j,row in enumerate(rows):
        end=effect(ref[j],decisions(engine,row))
        assert end['flips']==0 and abs(end['kl'])<1.e-10
    assert weight_id(w)==ref_meta['weights'][site]
    write(root,'decisions.json',results)
    write(root,'done.json',dict(indices=ids,weight_hash=True,seconds=time.monotonic()-t0,
          max_error=max(errors),replayed=len(errors),peak=torch.cuda.max_memory_allocated(),
          capacity=torch.cuda.get_device_properties(0).total_memory))
    print('DONE',ids,flush=True)


if __name__=='__main__':
    main()
