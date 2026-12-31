"""Compact summaries for each fixed output and condition. No gradient exports."""
import torch
from .matrix_ops import gram


class Targets:
    def __init__(self,weight,repeats,rows):
        width,cols=weight.shape
        assert repeats in (1,9) and set(rows)=={'T','I'}
        self.ids={}
        for tag,indices in rows.items():
            assert len(set(indices))==len(indices)==width//10 and min(indices)>=0 and max(indices)<width
            self.ids[tag]=torch.tensor(indices,device=weight.device)
        self.flat=weight.detach().new_empty((4,weight.numel()))
        self.total=torch.zeros_like(self.flat)
        self.shape=(4,width,cols)
        self.repeats=repeats
        self.index=0
        self.errors=[]
        self.settings=[]

    @torch.no_grad()
    def put(self,index,gradient,error):
        assert self.index==index and gradient.shape==self.shape[1:]
        assert gradient.dtype==torch.float32 and self.flat.dtype==torch.float32
        self.flat[index].copy_(gradient.flatten())
        self.errors.append(error)
        self.index+=1
        if self.index==4:
            self.settings.append(gram(self.flat))
            self.total.add_(self.flat,alpha=1/self.repeats)
            self.index=0

    @torch.no_grad()
    def result(self,limit):
        assert self.index==0 and len(self.settings)==self.repeats
        errs=torch.stack(self.errors)
        assert len(errs)==4*self.repeats and torch.isfinite(errs).all() and errs.max()<=limit
        full=self.total.view(self.shape)
        masked={tag:gram(full.index_select(1,ids).flatten(1)) for tag,ids in self.ids.items()}
        allg=torch.stack([gram(self.total),masked['T'],masked['I'],*self.settings])
        assert torch.isfinite(allg).all()
        z=allg.tolist()
        return dict(full=z[0],T=z[1],I=z[2],settings=z[3:],reconstruction=errs.tolist())
