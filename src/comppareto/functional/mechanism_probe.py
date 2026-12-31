"""T871. Paired Janus tasks, fixed histories, group derivatives and reversible edits."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .native import Janus, digest
from .cross import load_json, verify
from .measure import weight_id, write


def histories(engine, index, folder, ids):
    result = {}
    old = {r['prompt'].strip().lower() for r in (
        json.loads(s) for s in (Path(os.environ['DATA_ROOT'])/'micro-split.jsonl').read_text().splitlines() if s.strip())}
    for j in ids:
        row = index['rows'][str(j)]
        path = folder / f'{j}.png'
        assert digest(path) == row['sha256'] and row['prompt'].lower() not in old
        rec = engine.prepare(j, Image.open(path).convert('RGB'), row['prompt'])
        for side in ('U', 'G'):
            (x, y, _), roles = engine.batch({j: rec}, j, side, j, 0.)
            if side == 'U':
                x = x[:, :-1]
            else:
                null = x.clone()
                null[:, 1:rec[3].shape[1]-1] = engine.lm.get_input_embeddings()(
                    torch.tensor([engine.proc.pad_id], device='cuda'))
                x = torch.cat([x, null])
            p = x.shape[1] - y.numel()
            assert 0 < p == roles[side].start and x.shape[1] == roles[side].stop
            result[j, side] = (x.detach().float(), y[0], p, side)
    return result


def score(engine, hist, cfg, grad=False):
    x, y, p, side = hist
    z = engine.lm.model(inputs_embeds=x.detach().requires_grad_(grad), use_cache=False,
                        return_dict=True).last_hidden_state[:, p:]
    raw = (engine.lm.lm_head if side == 'U' else engine.model.gen_head)(z).float()
    logits = raw[0] if side == 'U' else raw[1] + cfg['cfg']*(raw[0]-raw[1])
    loss = F.cross_entropy(logits, y, reduction='none')
    return loss.mean(), loss[0], logits, raw


def capture(engine, sites, hist, cfg):
    cache = {}

    def hook(name):
        def keep(module, args, output):
            cache[name] = (args[0].detach().contiguous(), output)
        return keep
    hooks = [m.register_forward_hook(hook(k)) for k, m in sites.items()]
    try:
        with torch.enable_grad():
            loss = score(engine, hist, cfg, True)[0]
            grads = torch.autograd.grad(loss, [cache[n][1] for n in sites])
        return {n: (cache[n][0], grad.detach(), hist[2]) for n, grad in zip(sites, grads)}
    finally:
        for h in hooks:
            h.remove()


def right(x, need, heads):
    # Solve the smaller Gram eigenproblem. QR only reorthogonalizes the chosen group.
    x = x.double()
    small = x.shape[0] < x.shape[1]
    gram = x @ x.T if small else x.T @ x
    val, v = torch.linalg.eigh(gram)
    val = val.flip(0).clamp_min(0).sqrt()
    assert val[need-1] > 0
    v = v[:, -need:].flip(1)
    if small:
        v = x.T @ v / val[:need]
    gap = {str(i): float(1-val[i]/val[i-1]) for i in heads if 0 < i < len(val)}
    return v.float(), gap


def overlap(a, b):
    return float((a.T @ b).square().sum()/4)


def candidates(cache, site, w, cfg):
    axes, stable, gaps, top = {}, {}, {}, []
    for side, letter in zip(('U', 'G'), ('T', 'I')):
        parts = []
        for (j, s), sample in cache.items():
            if s == side:
                x, _, p = sample[site]
                a = x[:, p:].flatten(0, 1)
                parts.append(a / len(a)**.5)
        v, gaps[letter] = right(torch.cat(parts), 32, range(4, 33, 4))
        halves = [right(torch.cat(parts[k::2]), 32, [])[0] for k in range(2)]
        top.append(v)
        stable[letter+'32'] = overlap(*halves)/8
        for i in range(8):
            sl = slice(4*i, 4*i+4)
            axes[letter+str(i)] = v[:, sl]
            stable[letter+str(i)] = overlap(*(h[:, sl] for h in halves))
    join = torch.cat(top, dim=1)
    u, s, _ = torch.linalg.svd(join, full_matrices=False)
    axes['S'] = u[:, :4]
    gaps['S'] = float(1-s[4]/s[3])
    offsets = [i*min(w.shape)//3 for i in range(3)]
    v, gaps['W'] = right(w, offsets[-1]+4, offsets+[k+4 for k in offsets])
    for i, start in enumerate(offsets):
        axes['W'+str(i)] = v[:, start:start+4]
        axes['R'+str(i)] = torch.randn_like(v[:, :4])
    axes = {k: torch.linalg.qr(a)[0].contiguous() for k, a in axes.items()}
    gains = {k: float((w @ a).norm()) for k, a in axes.items()}
    radius = cfg['fraction']*min(gains.values())
    pairs = {a+'_'+b: overlap(axes[a], axes[b]) for a in axes for b in axes if a < b}
    return axes, dict(stability=stable, gaps=gaps, gains=gains, overlap=pairs, radius=radius,
                      alpha={k: radius/g for k, g in gains.items()})


def statistics(cache, site, axes, w, desc):
    v = torch.stack(list(axes.values()))
    coeff = torch.tensor(list(desc['alpha'].values()), device=w.device)
    a = (w @ v) * coeff[:, None, None]
    gram = a.transpose(1, 2) @ a
    rows = []
    for (j, side), sample in cache.items():
        x, g, p = sample[site]
        for label, sl in [('cond', slice(0, p)), ('pred', slice(p, None)), ('all', slice(None))]:
            xx, gg = x[:, sl].flatten(0, 1), g[:, sl].flatten(0, 1)
            z = xx @ v
            power = z.square().sum((1, 2))
            values = torch.stack([power/len(xx), power/xx.square().sum(),
                                  ((z @ gram)*z).sum((1, 2))/len(xx),
                                  -(z*(gg @ a)).sum((1, 2))], dim=1)
            assert torch.isfinite(values).all()
            for k, (energy, c, d, b) in zip(axes, values.tolist()):
                rows.append(dict(j=j, side=side, group=k, stage=label, energy=energy, C=c, D=d, B=b))
    match = {}
    for side in ('U', 'G'):
        power = {k: float(np.mean([r['D'] for r in rows if r['side'] == side and
                                   r['group'] == k and r['stage'] == 'all'])) for k in ('T0', 'I0')}
        match[side] = {k: (min(power.values())/p)**.5 for k, p in power.items()}
    desc.update(match=match, fit=rows)


def staged(engine, m, weight, hist, cfg, mode):
    p = hist[2]

    def change(module, args, output):
        changed = F.linear(args[0], weight, module.bias)
        if mode == 'hook':
            return changed
        if mode == 'cond':
            return torch.cat([changed[:, :p], output[:, p:]], 1)
        assert mode == 'pred'
        return torch.cat([output[:, :p], changed[:, p:]], 1)
    handle = m.register_forward_hook(change)
    try:
        return score(engine, hist, cfg)
    finally:
        handle.remove()


def edited(engine, m, orig, changed, hist, cfg):
    try:
        m.weight.copy_(changed)
        return score(engine, hist, cfg)
    finally:
        m.weight.copy_(orig)


def evaluate(engine, batch, sites, axes, desc, cfg, dest):
    initial = {n: m.weight.clone() for n, m in sites.items()}
    errors = []
    with (dest/'paired.jsonl').open('x') as f:
        for (j, side), hist in batch.items():
            y = hist[1]
            base = score(engine, hist, cfg)
            good = base[2].argmax(-1) == y

            def log(site, group, stage, result, dose):
                ce, first, logits, branches = result
                hit = logits.argmax(-1) == y
                vector = torch.stack([ce, first, good.sum(), (good & ~hit).sum(),
                                      (~good & hit).sum(), *[F.cross_entropy(b, y) for b in branches]])
                assert torch.isfinite(vector).all()
                loss, start, old, lost, new, *raw = vector.tolist()
                data = dict(j=j, side=side, site=site, group=group, stage=stage, dose=dose,
                            loss=loss, first=start, n=len(y), correct=int(old),
                            lost=int(lost), new=int(new), branch=raw)
                f.write(json.dumps(data, allow_nan=False)+'\n')

            def compare(a, b):
                error = max(float((a[k]-b[k]).abs().max()) for k in (2, 3))
                assert error <= 1e-4, error
                errors.append(error)

            log('base', '-', '-', base, 0.)
            for site, m in sites.items():
                orig = initial[site]
                compare(base, staged(engine, m, orig, hist, cfg, 'hook'))
                for key, v in axes[site].items():
                    alpha = desc[site]['alpha'][key]
                    delta = ((orig @ v) @ v.T)*alpha
                    changed = orig - delta
                    assert abs(float((changed-orig).norm())/desc[site]['radius']-1) < 1e-4
                    full = edited(engine, m, orig, changed, hist, cfg)
                    log(site, key, 'all', full, alpha)
                    if key in ('T0', 'I0'):
                        for mode in ('hook', 'cond', 'pred'):
                            partial = staged(engine, m, changed, hist, cfg, mode)
                            if mode == 'hook':
                                compare(full, partial)
                            log(site, key, mode, partial, alpha)
                        scale = desc[site]['match'][side][key]
                        matched = edited(engine, m, orig, orig-delta*scale, hist, cfg)
                        log(site, key, 'matched', matched, alpha*scale)
            compare(base, score(engine, hist, cfg))
            f.flush()
            print('DONE', j, side, float(base[0]), max(errors), flush=True)
    return max(errors)


@torch.no_grad()
def main():
    start = time.monotonic()
    env = os.environ
    root = Path(env['RUN_DIR'])
    folder = root.parent/'materials'
    path = Path('configs/condition')
    cfg = load_json(path/'mechanism.json')
    pilot = load_json(path/'pilot.json')
    assert digest(folder/'index.json') == cfg['index']
    index = load_json(folder/'index.json')
    assert index['file'] == cfg['sha256']
    check = env['PHASE'] == 'check'
    shard, total = int(env['SHARD']), int(env['TOTAL'])
    assert 0 <= shard < total == (1 if check else 4)
    assert env['FAMILY'] == 'janus' and torch.cuda.device_count() == 1
    ids = cfg['fit'] + cfg['cal'] if check else cfg['test'][shard::total]
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    engine = Janus(pilot)
    verified = verify(engine, 'janus', pilot)
    assert verified == 882
    engine.lm.model.layers.float()
    engine.lm.model.norm.float()
    engine.lm.lm_head.float()
    engine.model.gen_head.float()
    layer = engine.layers[cfg['layer']]
    sites = {'o': layer.self_attn.o_proj, 'down': layer.mlp.down_proj}
    hashes = {n: weight_id(m.weight) for n, m in sites.items()}
    write(root, 'meta.json', dict(family='janus', phase=env['PHASE'], shard=shard, total=total,
        revision=env['REV'], torch=torch.__version__, native=env['NATIVE_ID'], verified=verified,
        device=env['DEVICE_ID'], hashes={p.name:digest(p) for p in path.glob('*.json')},
        model=pilot['janus'], weights=hashes, indices=ids, index=cfg['index'],
        source={j:index['rows'][str(j)]['source'] for j in ids}))
    batch = histories(engine, index, folder, ids)
    print('PREPARED', ids, flush=True)
    if check:
        cache = {k: capture(engine, sites, h, cfg) for k, h in batch.items() if k[0] in cfg['fit']}
        axes, desc = {}, {}
        for n, m in sites.items():
            axes[n], desc[n] = candidates(cache, n, m.weight, cfg)
            statistics(cache, n, axes[n], m.weight, desc[n])
            print('FITTED', n, desc[n]['radius'], flush=True)
        np.savez(root/'axes.npz', **{n+'_'+k: v.cpu().numpy() for n in sites for k,v in axes[n].items()})
        write(root, 'fit.json', desc)
        del cache
        batch = {k:v for k,v in batch.items() if k[0] in cfg['cal']}
    else:
        fixed = root.parent/env['FIT_NAME']
        assert digest(fixed/'locked.json') == env['FIT_HASH']
        for k, h in load_json(fixed/'locked.json').items():
            assert digest(fixed/k) == h
        assert load_json(fixed/'meta.json')['weights'] == hashes
        desc = load_json(fixed/'fit.json')
        with np.load(fixed/'axes.npz', allow_pickle=False) as z:
            axes = {n: {k: torch.from_numpy(z[n+'_'+k]).cuda() for k in desc[n]['alpha']} for n in sites}
    err = evaluate(engine, batch, sites, axes, desc, cfg, root)
    assert hashes == {n: weight_id(m.weight) for n, m in sites.items()}
    if check:
        write(root, 'locked.json', {k:digest(root/k) for k in ('axes.npz','fit.json','meta.json','paired.jsonl')})
    write(root, 'done.json', dict(indices=ids, seconds=time.monotonic()-start, weight_hash=hashes,
          lock=digest(root/'locked.json') if check else env['FIT_HASH'], error=err,
          peak=torch.cuda.max_memory_allocated(), capacity=torch.cuda.get_device_properties(0).total_memory))
    print('SUCCESS', env['NAME'], time.monotonic()-start)


if __name__ == '__main__':
    main()
