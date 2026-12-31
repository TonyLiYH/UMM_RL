"""Small summaries of shared matrix gradients. All raw arrays stay on device."""
from __future__ import annotations

from itertools import combinations
import torch


def gram(flat: torch.Tensor, chunk: int = 131072) -> torch.Tensor:
    """Accumulate the Gram matrix without a full double copy."""
    n = flat.size(0)
    out = torch.zeros((n,n),dtype=torch.float64,device=flat.device)
    for part in flat.split(chunk,dim=1):
        y = part.double()
        out.addmm_(y,y.T)
    return out


def spectral(gradient: torch.Tensor, left: torch.Tensor,
             rotated_weight: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    """Coefficient against -U_b U_b^T W / ||U_b^T W||_F for each group b."""
    z = left.T @ gradient
    score = (z*rotated_weight).reshape(norms.numel(),-1).sum(1,dtype=torch.float64)
    return -score/norms.double()


def strata(weight: torch.Tensor, count: int) -> torch.Tensor:
    def group(v: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(v,stable=True)
        assert order.numel()%count == 0
        result = torch.empty_like(order)
        result[order] = torch.arange(len(order),device=order.device)*count//len(order)
        return result
    square = weight.detach().double().square()
    row,col = group(square.sum(1)),group(square.sum(0))
    return (count*row[:,None]+col[None,:]).flatten()


def top_mask(x: torch.Tensor, k: int) -> torch.Tensor:
    """Use the order statistic only as a threshold. Break ties in index order."""
    assert x.ndim==1 and 0<k<x.numel() and torch.isfinite(x).all()
    cut = torch.kthvalue(x,x.numel()-k+1).values
    keep = x>cut
    extra = k-int(keep.sum())
    if extra:
        tied = (x==cut).nonzero(as_tuple=True)[0]
        keep[tied[:extra]] = True
    assert keep.sum()==k
    return keep


def overlaps(flat: torch.Tensor, weight: torch.Tensor, cfg: dict) -> dict:
    """Rows are pair-major, then TX, IX, TD, ID. Each half uses independent scores."""
    assert flat.shape == (64,weight.numel())
    n = flat.size(1)
    k = int(cfg['fraction']*n)
    ids = strata(weight,cfg['strata'])
    bins = cfg['strata']**2
    counts = torch.bincount(ids,minlength=bins)
    assert (counts>0).all()
    out = dict(n=n,k=k,counts=counts.tolist(),scores={})
    for method in ('mean_square','square_mean'):
        masks = {}
        sizes = {}
        for i,reading in enumerate(cfg['readings']):
            for parity in (0,1):
                rows = flat[parity*4+i::8]
                assert len(rows)==8
                if method=='mean_square':
                    values = rows.square().mean(0)
                else:
                    values = rows.mean(0).square()
                key = reading+str(parity)
                masks[key] = top_mask(values,k)
                sizes[key] = torch.bincount(ids[masks[key]],minlength=bins)
        crossing = {}
        for a,b in combinations(masks,2):
            common = int((masks[a] & masks[b]).sum())
            expected = float((sizes[a].double()*sizes[b]/counts).sum())
            crossing[a+'_'+b] = dict(both=common,iou=common/(2*k-common),
                                       uniform=k*k/n,by_stratum=expected)
        out['scores'][method] = dict(sizes={k:v.tolist() for k,v in sizes.items()},pairs=crossing)
    return out


def summaries(flat: torch.Tensor, basis, gate: torch.Tensor, cfg: dict) -> dict:
    """Independently compare weight-space projections with direct gate derivatives."""
    p = basis.p
    weight = p.layer.weight.detach()
    projected = p.left.T @ weight
    coeff = torch.stack([spectral(v.view_as(weight),p.left,projected,basis.norm) for v in flat])
    gram_all = gram(flat)
    gram_spectral = coeff @ coeff.T
    assert torch.isfinite(gram_all).all() and torch.isfinite(coeff).all()
    tol,eps = cfg['projection_tolerance'],cfg['min_norm']
    assert (gram_all.diag()>0).all()
    reference = torch.linalg.vector_norm(gate,dim=1).clamp_min(eps)
    errors = torch.linalg.vector_norm(coeff-gate,dim=1)/reference
    closure = ((gram_spectral.diag()-gram_all.diag())/
               gram_all.diag().clamp_min(eps**2)).max()
    result = dict(full=gram_all.tolist(),projected=coeff.tolist(),direct=gate.tolist(),
                  agreement=errors.tolist(),excess=float(closure),
                  valid=bool((errors<=tol).all() and closure<=tol))
    if len(flat)==64:
        result['overlap'] = overlaps(flat,weight,cfg)
    return result
