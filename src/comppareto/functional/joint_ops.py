"""Matched losses, forward second moments and same-direction projections."""
from hashlib import sha256

import torch


def fingerprint(ids):
    return sha256(ids.contiguous().cpu().numpy().tobytes()).hexdigest()


def draw(a,cols,seed):
    g=torch.Generator(device=a.device).manual_seed(seed)
    return torch.randn(len(a),cols,generator=g,dtype=a.dtype,device=a.device)


def principal(a,seed):
    """Block subspace iteration with re-orthogonalization."""
    q=draw(a,min(64,len(a)),seed)
    for _ in range(8):
        q=torch.linalg.qr(a@q,mode='reduced')[0]
    w,u=torch.linalg.eigh(q.T@(a@q))
    return w.flip(0),q@u.flip(1)


def spaces(covs,conf):
    out={}
    for center in [False,True]:
        mats={}
        for key,(second,mean) in covs.items():
            z=second-torch.outer(mean,mean) if center else second
            mats[key]=(z+z.T)*.5
        bases={s:principal(m,conf['seed']) for s,m in mats.items()}
        for key,c in mats.items():
            task,h=key
            w,v=bases[key]
            rand=torch.linalg.qr(draw(c,32,conf['seed']+1))[0]
            for k in conf['ranks']:
                a=v[:,:k]
                err=(c@a-a*w[:k]).norm()/w[:k].norm().clamp_min(1.e-12)
                entry=dict(eigen=w[:k].tolist(),residual=float(err),
                           reliable=bool(err<=.05 and w[k-1]>w[0]*1.e-6),
                           participation=float((c.trace()/c.norm().clamp_min(1.e-12))**2),
                           evaluation={})
                for target in 'TI':
                    b=mats[target,1-h]
                    assert b.trace()>0
                    other=bases[target,1-h][1][:,:k]
                    r=rand[:,:k]
                    entry['evaluation'][target]=dict(
                        capture=float(((b@a)*a).sum()/b.trace()),
                        random=float(((b@r)*r).sum()/b.trace()),
                        cosines=torch.linalg.svdvals(a.T@other).tolist())
                out[f'{int(center)}_{task}{h}_{k}']=entry
    return out


def rank(v,k):
    return torch.argsort(v,descending=True,stable=True,dim=-1)[...,:k]


def screen(flat,weight,fit,conf):
    """Fit rows and column rankings on one parity only."""
    ht=fit
    scores={t:g[ht::2].square().mean(0) for t,g in flat.items()}
    k=len(weight)//10
    r={t:rank(s.sum(1),k) for t,s in scores.items()}
    rows=r['T'][torch.isin(r['T'],r['I'])].sort().values
    result=dict(rows=rows.tolist(),k=k,arms={})
    if not len(rows):
        return result
    held={t:g[1-ht::2].index_select(1,rows).square() for t,g in flat.items()}
    for t in 'TI':
        score=scores[t][rows]
        pure=conf['input'][t]
        col=score.sum(0)
        for frac in conf['fractions']:
            n=int(weight.size(1)*frac)
            within=rank(score,n)
            data=result['arms'][t+str(frac)]={}
            for name,ids in [('within',within),('common',rank(col,n).expand_as(within)),
                             ('input',rank(pure,n).expand_as(within)),
                             ('wanda',rank(weight[rows].square()*pure,n))]:
                z=data[name]=dict(count=ids.numel(),hash=fingerprint(ids),coverage={})
                for task,x in held.items():
                    den=x.sum((1,2),dtype=torch.float64)
                    assert (den>0).all()
                    z['coverage'][task]=(x.gather(2,ids.expand(len(x),-1,-1)).sum((1,2),dtype=torch.float64)/den).tolist()
    return result


class Joint:
    def __init__(self,basis,count,conf):
        self.b=basis
        self.conf=conf
        self.w=w=basis.p.layer.weight.detach()
        self.n=count
        self.grads={t:w.new_zeros(count,*w.shape) for t in 'TI'}
        self.covs={s:{} for s in ('input','output')}
        self.logs={}
        self.rot=[]
        for u in [basis.p.left,basis.p.null]:
            rw=u.T@w
            norms=rw.double().reshape(16,-1).norm(dim=1)
            assert (norms>0).all()
            self.rot.append((u,rw,norms))

    def add(self,task,i,repeat,x,y,grad,gate,roles,start,err):
        assert x.size(0)==y.size(0)==1 and x.shape[1]==y.shape[1]
        key=(task,i%2)
        row=self.logs.setdefault((task,i),dict(count=0,errors=[],pred=[],cond=[],energy=[],gate=[]))
        alpha=.5/repeat
        row['count']+=1
        row['errors'].append(float(err))
        self.grads[task][i].add_(grad,alpha=alpha)
        pos,context=(roles['U'],roles['visual']) if task=='T' else (roles['G'],roles['prompt'])
        assert context.stop<=pos.start+start and pos.stop<=x.shape[1]
        inp=x[0,pos][start:]
        out=y[0,pos][start:]
        cond=x[0,context]
        assert len(inp)>0 and len(cond)>0
        for s,a in [('input',inp),('output',out)]:
            z=self.covs[s]
            if key not in z:
                z[key]=(a.new_zeros(a.size(1),a.size(1)),a.new_zeros(a.size(1)))
            second,mean=z[key]
            scale=alpha/(len(a)*max(self.n//2,1))
            second.addmm_(a.T,a,alpha=scale)
            mean.add_(a.sum(0),alpha=scale)
        if 'condition' not in row:
            row['condition']=cond.new_zeros(cond.size(1))
        row['condition'].add_(cond.square().mean(0),alpha=alpha)
        row['pred'].append(len(out))
        row['cond'].append(len(cond))
        energy=out.square().sum(dtype=torch.float64)/len(out)
        local=(inp@self.w.T-out).norm()/out.norm().clamp_min(1.e-8)
        bands=torch.stack([(out@u).square().reshape(len(out),16,-1).sum((0,2),dtype=torch.float64)/len(out)
                           for u,_,_ in self.rot])
        closure=(bands.sum(1)/energy-1).abs().max()
        assert max(float(local),float(closure),float(err))<=self.conf['closure']
        row['energy'].append((energy,bands,local,closure))
        row['gate'].append(gate)

    def finish(self):
        logs={}
        for (task,i),r in self.logs.items():
            g=self.grads[task][i]
            z=torch.stack([-(u.T@g*rw).reshape(16,-1).sum(1,dtype=torch.float64)/n for u,rw,n in self.rot])
            check=torch.stack(r.pop('gate')).mean(0)
            discrepancy=(z[0]-check).norm()/check.norm().clamp_min(1.e-8)
            assert discrepancy<=self.conf['norm_replay'],float(discrepancy)
            e,b,l,c=zip(*r.pop('energy'))
            bands=torch.stack(b).mean(0)
            denom=torch.stack([n.square() for _,_,n in self.rot])
            cond=r.pop('condition')
            logs[task+str(i)]=dict(**r,norm=float(g.double().norm()),projection=z.tolist(),
                condition=cond.tolist(),output=float(torch.stack(e).mean()),energy=bands.tolist(),
                F=(bands/denom).tolist(),local=float(max(l)),closure=float(max(c)),direct=float(discrepancy))
        out=dict(pairs=logs,weight_norms=[n.tolist() for _,_,n in self.rot])
        if self.n>1:
            out['screen']={}
            for h in (0,1):
                diag={t:self.covs['input'][t,h][0].diagonal() for t in 'TI'}
                out['screen'][str(h)]=screen(self.grads,self.w,h,dict(self.conf,input=diag))
            for s,d in self.covs.items():
                out[s]=spaces(d,self.conf)
        return out
