"""Evaluate frozen, cross-fitted directions at two doses on their opposite photo half."""
from __future__ import annotations

from pathlib import Path
import os
import time
import torch
import torch.nn.functional as F

from .cross import Basis, install, load_json, verify, single
from .native import Janus, Show, digest, inputs
from .photo_index import indexed
from .measure import Projection, weight_id, write


from .native import chat
from .spans import verify_spans, compare_shared


def words(engine,family,text):
    if family=='show':
        return engine.tok(text,add_special_tokens=False).input_ids
    p=engine.proc
    s=p.apply_sft_template_for_multi_turn_prompts(
        conversations=chat(text),sft_format=p.sft_format,system_prompt='')+p.image_start_tag
    t=p.tokenizer(s,return_offsets_mapping=True)
    lo=s.index(text)
    v=[i for i,(a,b) in enumerate(t.offset_mapping) if a<lo+len(text) and b>lo]
    seq=t.input_ids[v[0]:v[-1]+1]
    assert p.tokenizer.decode(seq).strip()==text
    return seq


def prepare_photo(engine,family,items,seed):
    data={}
    for j,(i,im,caption,_) in enumerate(items):
        if family=='janus':
            prepared=engine.prepare(i,im,caption)
            data[j]=tuple(v.float() if isinstance(v,torch.Tensor) and v.is_floating_point() else v
                          for v in prepared)
        else:
            pixels=engine.transform(im,resolution=432)[None,:,None].cuda().float()
            x=engine.vae.sample(pixels,deterministic=True).squeeze(2)
            assert x.shape==(1,16,54,54)
            generator=torch.Generator(device='cuda').manual_seed(seed)
            noise=torch.randn(x.shape,device='cuda',generator=generator)
            data[j]=(x,noise,engine.tok(caption,add_special_tokens=False).input_ids)
    lengths=[int(data[j][2].numel()) if family=='janus' else len(data[j][2]) for j in (0,1)]
    assert min(lengths)>0
    return data,lengths


def score(engine,family,side,batch):
    if side=='G':
        return single(engine,family,True,batch).float().reshape(1)
    if family=='janus':
        x,target,_=batch
        h=engine.lm.model(inputs_embeds=x,use_cache=False,return_dict=True).last_hidden_state
        logits=engine.lm.lm_head(h[:,-target.numel()-1:-1])[0]
        labels=target[0]
    else:
        args,_,loc=batch
        logits=engine.model(**args)[0][0,loc]
        labels=args['text_labels'][0]
        labels=labels[labels!=-100]
    return F.cross_entropy(logits.float(),labels,reduction='none')


def janus_width(batch: tuple, width: int) -> tuple:
    x, target, side = batch
    assert side == 'U' and target.shape[0] == 1 and width >= target.shape[1]
    extra = width - target.shape[1]
    return F.pad(x, (0,0,0,extra)), F.pad(target, (0,extra),value=-100), side


def evaluate(engine,family,data,lengths,side,t,seed,bases,plan,doses,start,spec,width):
    if family=='show' and side=='G':
        generator=torch.Generator(device='cuda').manual_seed(seed)
        noise=torch.randn(data[0][0].shape,device='cuda',generator=generator)
        data={k:(x,noise,y) for k,(x,_,y) in data.items()}
        assert torch.equal(data[0][1],data[1][1])
    batches=[engine.batch(data,i,side,j,t)[0] for i in (0,1) for j in (0,1)]
    if family=='show':
        for args,_,_ in batches:
            args['t']=torch.tensor([t],device='cuda',dtype=torch.float32)
            args['attention_mask']=args['attention_mask'].float()

    original=None
    if family=='janus' and side=='U':
        original=[float(single(engine,family,True,b)) for b in batches]
        batches=[janus_width(b,width) for b in batches]
    errors=[0.]

    def four(gates):
        cells=[]
        for k,batch in enumerate(batches):
            with install(bases,gates):
                vals=score(engine,family,side,batch)
            assert torch.isfinite(vals).all()
            if side=='U':
                if original is not None:
                    assert vals.numel()==width and torch.count_nonzero(vals[lengths[k//2]:])==0
                    vals=vals[:lengths[k//2]]
                assert vals.numel()==lengths[k//2]
                cells.append(vals.tolist())
            else:
                cells.append([float(vals)])
        if side=='U':
            errors.append(compare_shared(cells,start))
        return cells

    base=four({})
    native=[float(single(engine,family,True,b)) for b in batches]
    error=max(abs(sum(v)/len(v)-n) for n,v in zip(native,base))
    assert error<1e-5,error
    out=dict(side=side,t=t,seed=seed,base=base,native_error=error,edits={})
    if original is not None:
        out.update(width=width,original_native=original,padded_native=native)
    for m,settings in plan.items():
        e=out['edits'][m]={}
        for key,vector in settings['directions'].items():
            v=torch.tensor(vector,dtype=torch.float32,device='cuda')
            assert abs(float(v.norm())-settings['radius'])<=1e-5
            assert float(abs(v/bases[m].norm).max())<=.500001
            e[key]=[[four({m:sign*amount*v}) for sign in (1,-1)] for amount in doses]
    after=four({})
    out['restored']=max(abs(a-b) for x,y in zip(base,after) for a,b in zip(x,y))
    assert out['restored']<1e-5
    out['prefix_error']=max(errors)
    assert max(errors)<spec['prefix_tolerance'],max(errors)
    return out


@torch.no_grad()
def main():
    started=time.monotonic()
    env=os.environ
    family,phase=env['FAMILY'],env['PHASE']
    shard,total=int(env['SHARD']),int(env['TOTAL'])
    assert phase in ('check','test') and env['PRECISION']=='fp32' and 0<=shard<total
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    root=Path(env['RUN_DIR'])
    cfgroot=Path('configs/condition')
    cfg=load_json(cfgroot/'pilot.json')
    spec=load_json(cfgroot/'fact-transfer.json')
    refit=load_json(cfgroot/'joint-protection.json')
    assert digest(cfgroot/'fact-transfer.json')==refit['source_config']
    assert digest(cfgroot/'profiles.json')==refit['profiles_sha']
    plans=refit['families'][family]
    doses=refit['doses']
    assert doses==[1.,.5]
    photos=indexed(inputs(cfg),Path(env["DATA_ROOT"]),digest,cfg["png_list_sha256"])
    torch.manual_seed(spec['seed'])
    torch.set_float32_matmul_precision('highest')
    engine=(Janus if family=='janus' else Show)(cfg)
    count=verify(engine,family,cfg)
    if family=='show':
        engine.model.float()
    else:
        engine.lm.model.layers.float()
        engine.lm.model.norm.float()
        engine.lm.lm_head.float()
        engine.model.gen_head.float()
    layer=engine.layers[cfg[family]['layers'][1]]
    bases={k:Basis(Projection(mod,k,cfg,h)) for k,mod,h in [
        ('o',layer.self_attn.o_proj,cfg[family]['heads']),('down',layer.mlp.down_proj,0)]}
    for k,b in bases.items():
        assert b.meta()['hash']==plans[k]['sha'] and b.meta()['norm']==plans[k]['norm']
    layout={}
    tok=engine.proc.tokenizer if family=='janus' else engine.tok
    for typ,stem in spec['stems'].items():
        prefix=words(engine,family,stem)
        seq=[words(engine,family,stem+' '+s) for s in spec['labels']]
        for s,tokens in zip(spec['labels'],seq):
            assert tok.decode(tokens[len(prefix):]).strip()==s
        layout[typ]=dict(prefix=prefix,tokens=seq)
    verify_spans(layout)
    write(root,'meta.json',dict(family=family,phase=phase,revision=env['REV'],shard=shard,total=total,
             torch=torch.__version__,precision=env['PRECISION'],native=env['NATIVE_ID'],
             layout=layout,verified=count,device=env['DEVICE_ID'],hashes={p.name:digest(p) for p in cfgroot.glob('*.json')},
             datasets={k:cfg[k] for k in ('png_list_sha256','pairs_sha256')},
             basis={k:b.meta() for k,b in bases.items()}))
    check=phase=='check'
    ids=[0] if check else list(range(shard,len(spec['pairs']),total))
    assert ids
    for i in ids:
        fold=1-i%2
        plan={m:s['folds'][str(fold)] for m,s in plans.items()}
        for v in plan.values():
            assert i in v['test'] and i not in v['train'] and list(v['directions'])==refit['names']
        pair=spec['pairs'][i]
        items=[photos[j] for j in pair]
        assert [v[0] for v in items]==pair
        seed=spec['seed']+i
        row=dict(id=i,fit_parity=fold,indices=pair,hashes=[v[3] for v in items],measure=[])
        tasks=[]
        for typ,stem in spec['stems'].items():
            if typ!="C": continue
            named=[(j,im,stem+' '+spec['labels'][j],h) for j,im,_,h in items]
            data,lengths=prepare_photo(engine,family,named,seed)
            for k,j in enumerate(pair):
                got=data[k][2]
                if family=='janus':
                    got=got[0].tolist()
                assert got==layout[typ]['tokens'][j]
            start=len(layout[typ]['prefix'])
            tasks.append((typ,'U',data,lengths,1.,seed,start))
        _,_,dc,lc,_,_,_=tasks[0]
        if family=='janus':
            tasks.append(('G','G',dc,lc,spec['middle'],seed,0))
        else:
            tasks.extend(('G','G',dc,lc,t,seed+o,0) for o in spec['offsets'] for t in spec['grid']
                         if not check or (o==0 and t==0.))
        for typ,side,data,lengths,t,rng,start in tasks:
            width=max(map(len,layout[typ]['tokens'])) if side=='U' else 0
            result=evaluate(engine,family,data,lengths,side,t,rng,bases,plan,doses,start,spec,width)
            row['measure'].append(dict(template=typ,start=start,lengths=lengths,**result))
            print('cell',i,typ,t,rng,flush=True)
        write(root,f'pair-{i:03d}.json',row)
        print('pair',i,flush=True)
    for b in bases.values():
        assert weight_id(b.p.layer.weight)==b.p.weight_hash
    torch.cuda.synchronize()
    write(root,'done.json',dict(indices=ids,weight_hash=True,seconds=time.monotonic()-started,
          peak=torch.cuda.max_memory_allocated()))
    print('DONE',ids,flush=True)


if __name__=='__main__':
    main()
