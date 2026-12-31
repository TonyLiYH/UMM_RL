"""Per-row energies and projections onto two fitted task means, in bounded memory."""
import numpy as np
import torch


def rows(flat,shape):
    m,n=flat.shape
    width,cols=shape
    assert m in (4,64) and n==width*cols and flat.dtype==torch.float32
    folds=1 if m==4 else 2
    val=flat.view(m,width,cols)
    out=torch.empty((m,width),dtype=torch.float64,device=flat.device)
    projected=torch.empty((folds,2,m,width),dtype=out.dtype,device=flat.device)
    for i in range(0,width,32):
        block=val[:,i:i+32].double()
        out[:,i:i+32]=block.square().sum(-1)
        for h in range(folds):
            mu=block.reshape(m//4,4,block.shape[1],cols)[h::2,:2].mean(0)
            projected[h,:,:,i:i+32]=torch.einsum('trc,mrc->tmr',mu,block)
    return out.cpu().numpy(),projected.cpu().numpy()


def write_rows(path,flat,shape):
    energy,projection=rows(flat,shape)
    assert np.isfinite(energy).all() and np.isfinite(projection).all()
    np.savez(path,energy=energy,projection=projection)
