"""Measure endpoint Gram matrices for text and image objectives."""
from __future__ import annotations

import os
import time
from pathlib import Path
import torch

from .cross import Basis, load_json, verify
from .target_ops import Targets
from .measure import Projection, weight_id, write
from .native import Janus, Show, digest, inputs
from .photo_index import indexed

from .text_image import prepare_photo


from .matrix_gradients import layout_for
from .text_image import janus_width,score
from .spans import compare_shared
from .cross import single
from .signal_derivative import derivative



def measure(engine, family: str, side: str, data: dict, t: float, seed: int, lengths: list,
            start: int, width: int, bases: dict, spec: dict, config: dict, stats: dict) -> dict:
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
        for n,key in enumerate(bases):
            stats[key].put(index,grad[n],parts[key][1])
        del grad,parts
    prefix = compare_shared(cells,start) if side=='U' else 0.
    assert prefix < spec['prefix_tolerance']
    assert max(worst_native,worst_replay)<config['baseline_tolerance']
    return dict(side=side,t=t,seed=seed,lengths=lengths,start=start,base=cells,
                prefix=prefix,native=worst_native,replay=worst_replay)


@torch.no_grad()
def main() -> None:
    started = time.monotonic()
    env = os.environ
    family,phase = env['FAMILY'],env['PHASE']
    shard,total = int(env['SHARD']),int(env['TOTAL'])
    check = phase=='check'
    assert phase in ('check','test') and env['PRECISION']=='fp32'
    assert total==(1 if check else 3) and 0<=shard<total
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    root,cfg = Path(env['RUN_DIR']),Path('configs/condition')
    pilot = load_json(cfg/'pilot.json')
    spec = load_json(cfg/'fact-transfer.json')
    origin = load_json(cfg/'full-spectrum.json')
    config = load_json(cfg/'matrix-gradients.json')
    assert digest(cfg/'fact-transfer.json')==origin['source_config']
    assert config['families'][family]==pilot[family]['layers']
    assert config['readings']==['TX','IX','TD','ID'] and config['sites']==['o','down']
    assert config['bins']==pilot['bins']==16 and len(spec['pairs'])==config['pairs']==16
    photos = indexed(inputs(pilot),Path(env['DATA_ROOT']),digest,pilot['png_list_sha256'])
    torch.manual_seed(spec['seed'])
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    engine = (Janus if family=='janus' else Show)(pilot)
    count = verify(engine,family,pilot)
    if family=='show':
        engine.model.float()
    else:
        engine.lm.model.layers.float()
        engine.lm.model.norm.float()
        engine.lm.lm_head.float()
        engine.model.gen_head.float()
    position = 1 if check else shard
    depth = config['families'][family][position]
    layer = engine.layers[depth]
    bases = {k:Basis(Projection(m,k,pilot,h)) for k,m,h in [
        ('o',layer.self_attn.o_proj,pilot[family]['heads']),('down',layer.mlp.down_proj,0)]}
    assert list(bases)==config['sites']
    for key,basis in bases.items():
        if position==1:
            reference = origin['families'][family][key]
            assert basis.meta()['hash']==reference['sha'] and basis.meta()['norm']==reference['norm']
        basis.p.layer.weight.requires_grad_(True)
    assert sum(x.requires_grad for x in engine.model.parameters())==2
    layout = layout_for(engine,family,spec)
    write(root,'meta.json',dict(family=family,phase=phase,revision=env['REV'],shard=shard,total=total,
          layer=depth,torch=torch.__version__,precision=env['PRECISION'],native=env['NATIVE_ID'],
          layout=layout,verified=count,device=env['DEVICE_ID'],hashes={p.name:digest(p) for p in cfg.glob('*.json')},
          datasets={k:pilot[k] for k in ('png_list_sha256','pairs_sha256')},
          basis={k:b.meta() for k,b in bases.items()}))
    ids = [0] if check else list(range(config['pairs']))
    masks=load_json(cfg/'held-rows.json')[family][str(depth)]
    limit=load_json(cfg/'per-target.json')['gradient']
    start = len(layout['C']['prefix'])
    width = max(map(len,layout['C']['tokens']))
    for i in ids:
        pair,seed = spec['pairs'][i],spec['seed']+i
        assert pair==[2*i,2*i+1]
        items = [photos[j] for j in pair]
        named = [(j,im,spec['stems']['C']+' '+spec['labels'][j],h) for j,im,_,h in items]
        data,lengths = prepare_photo(engine,family,named,seed)
        for k,j in enumerate(pair):
            got = data[k][2]
            if family=='janus':
                got = got[0].tolist()
            assert got==layout['C']['tokens'][j]
        gen = ([(spec['middle'],seed)] if family=='janus' else
               [(t,seed+offset) for offset in spec['offsets'] for t in spec['grid']
                if not check or (t==0 and offset==0)])
        assert len(gen)==(1 if check or family=='janus' else 9)
        records=[]
        summaries={}
        h=1-i%2
        for side,settings in [('U',[(1.,seed)]),('G',gen)]:
            stats={key:Targets(b.p.layer.weight,len(settings),masks[key+'_'+str(h)]) for key,b in bases.items()}
            for t,noiseseed in settings:
                first,span=(start,width) if side=='U' else (0,0)
                records.append(measure(engine,family,side,data,t,noiseseed,lengths,first,span,
                                       bases,spec,config,stats))
            summaries[side]={key:v.result(limit) for key,v in stats.items()}
            del stats
        write(root,f'pair-{i:03d}.json',dict(id=i,indices=pair,hashes=[q[3] for q in items],cells=records,fit=h,grams=summaries))
        print('pair',i,'elapsed',round(time.monotonic()-started,2),flush=True)
    for key,basis in bases.items():
        weight = basis.p.layer.weight
        weight.requires_grad_(False)
        assert weight_id(weight)==basis.p.weight_hash and weight.grad is None
    torch.cuda.synchronize()
    write(root,'done.json',dict(indices=ids,weight_hash=True,seconds=time.monotonic()-started,
          peak=torch.cuda.max_memory_allocated(),capacity=torch.cuda.get_device_properties(0).total_memory))
    print('DONE',ids,flush=True)


if __name__=='__main__':
    main()
