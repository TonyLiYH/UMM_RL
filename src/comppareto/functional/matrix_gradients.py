"""Full, projected and residual sensitivity of shared text and image matrices."""
from __future__ import annotations

import os
import time
from pathlib import Path
import torch

from .cross import Basis, install, load_json, single, verify
from .matrix_ops import summaries
from .measure import Projection, weight_id, write
from .native import Janus, Show, digest, inputs
from .photo_index import indexed
from .spans import compare_shared, verify_spans
from .text_image import janus_width, prepare_photo, score, words


def derivative(engine, family: str, batch: tuple, side: str, start: int, length: int,
               bases: dict) -> tuple[list, tuple]:
    weights = tuple(b.p.layer.weight for b in bases.values())
    assert all(w.requires_grad and w.is_leaf and w.dtype==torch.float32 for w in weights)
    with torch.enable_grad():
        gates = {k:torch.zeros(b.p.bins,device=w.device,requires_grad=True)
                 for w,(k,b) in zip(weights,bases.items(),strict=True)}
        with install(bases,gates):
            loss = score(engine,family,side,batch)
        if side=='U':
            assert 0<start<length<=loss.numel() and torch.count_nonzero(loss[length:])==0
            loss = loss[:length]
        else:
            assert start==0 and loss.numel()==1
        value = loss[start:].sum()
        assert value.requires_grad and torch.isfinite(value)
        gradients = torch.autograd.grad(value, weights+tuple(gates.values()))
    assert all(w.grad is None for w in weights)
    return loss.detach().tolist(),gradients


def measure(engine, family: str, side: str, data: dict, t: float, seed: int, lengths: list,
            start: int, width: int, bases: dict, flat: dict, gate: dict, row: int,
            repeats: int, spec: dict, config: dict) -> dict:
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
        values,grad = derivative(engine,family,batch,side,start,lengths[i],bases)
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


def layout_for(engine, family: str, spec: dict) -> dict:
    tok = engine.proc.tokenizer if family=='janus' else engine.tok
    layout = {}
    for typ,stem in spec['stems'].items():
        prefix = words(engine,family,stem)
        seq = [words(engine,family,stem+' '+s) for s in spec['labels']]
        for s,tokens in zip(spec['labels'],seq,strict=True):
            assert tok.decode(tokens[len(prefix):]).strip()==s
        layout[typ] = dict(prefix=prefix,tokens=seq)
    verify_spans(layout)
    return layout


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
    flat = {k:torch.zeros((4*len(ids),b.p.layer.weight.numel()),device='cuda',dtype=torch.float32)
            for k,b in bases.items()}
    gate = {k:torch.zeros((4*len(ids),16),device='cuda',dtype=torch.float64) for k in bases}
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
        records = [measure(engine,family,'U',data,1.,seed,lengths,start,width,
                           bases,flat,gate,4*i,1,spec,config)]
        for t,s in gen:
            records.append(measure(engine,family,'G',data,t,s,lengths,0,0,
                                   bases,flat,gate,4*i+1,len(gen),spec,config))
        for key in bases:
            norms = flat[key][4*i:4*i+4].norm(dim=1)
            assert (norms>0).all() and torch.isfinite(norms).all()
        write(root,f'pair-{i:03d}.json',dict(id=i,indices=pair,hashes=[q[3] for q in items],cells=records))
        print('pair',i,'elapsed',round(time.monotonic()-started,2),flush=True)
    for key,basis in bases.items():
        weight = basis.p.layer.weight
        weight.requires_grad_(False)
        assert weight_id(weight)==basis.p.weight_hash and weight.grad is None
        result = summaries(flat[key],basis,gate[key],config)
        write(root,key+'.json',result)
        print('projection',key,max(result['agreement']),flush=True)
        assert result['valid'],key
    torch.cuda.synchronize()
    write(root,'done.json',dict(indices=ids,weight_hash=True,seconds=time.monotonic()-started,
          peak=torch.cuda.max_memory_allocated(),capacity=torch.cuda.get_device_properties(0).total_memory))
    print('DONE',ids,flush=True)


if __name__=='__main__':
    main()
