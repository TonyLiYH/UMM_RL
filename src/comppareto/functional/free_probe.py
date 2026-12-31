"""Decode text and images from the same Janus weight edit, without target histories."""
from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from .coverage_probe import conditions
from .cross import load_json, verify
from .free_facts import targets, pixels, counts
from .measure import weight_id, write
from .native import Janus, digest, chat


def prepare(engine: Janus, config: dict, rows: list) -> tuple:
    proc = engine.proc
    batches, groups = [], defaultdict(list)
    for row in rows:
        image = Image.fromarray(pixels(row, config))
        b = proc(conversations=chat('<image_placeholder>\n' + config['question']),
                 images=[image], force_batchify=True)
        z = engine.model.prepare_inputs_embeds(
            input_ids=b.input_ids.cuda(), pixel_values=b.pixel_values.cuda().bfloat16(),
            images_seq_mask=b.images_seq_mask.cuda(), images_emb_mask=b.images_emb_mask.cuda())
        assert int(b.images_seq_mask.sum()) == 576
        batches.append(z.float())
        p = proc.apply_sft_template_for_multi_turn_prompts(
            conversations=chat(row['prompt']), sft_format=proc.sft_format, system_prompt='')
        ids = proc.tokenizer.encode(p + proc.image_start_tag)
        groups[len(ids)].append((row['id'], ids))
    prompts = []
    for group in groups.values():
        idx, ids = zip(*group)
        tokens = torch.tensor(ids, device='cuda').repeat_interleave(2, dim=0)
        tokens[1::2, 1:-1] = proc.pad_id
        z = engine.lm.get_input_embeddings()(tokens).float()
        prompts.append((list(idx), z))
    return torch.cat(batches), prompts


def step(engine: Janus, x: torch.Tensor, cache) -> tuple:
    out = engine.lm.model(inputs_embeds=x, use_cache=True, past_key_values=cache, return_dict=True)
    assert out.past_key_values is not None
    return out.last_hidden_state[:, -1], out.past_key_values


def describe(engine: Janus, z: torch.Tensor, config: dict) -> list:
    tokenizer = engine.proc.tokenizer
    eos = tokenizer.eos_token_id
    assert isinstance(eos, int)
    cache, seq = None, []
    finished = torch.zeros(z.shape[0], device='cuda', dtype=torch.bool)
    for _ in range(config['token_limit']):
        hidden, cache = step(engine, z, cache)
        logits = engine.lm.lm_head(hidden)
        token = logits.argmax(-1)
        token = token.masked_fill(~torch.isfinite(logits).all(1), -1)
        seq.append(token)
        finished |= token == eos
        if finished.all():
            break
        z = engine.lm.get_input_embeddings()(token[:, None]).float()
    captions = []
    for ids in torch.stack(seq, 1).tolist():
        if eos in ids:
            ids = ids[:ids.index(eos)+1]
        assert min(ids) >= 0
        captions.append(dict(tokens=ids, text=tokenizer.decode(ids, skip_special_tokens=True),
                             ended=ids[-1] == eos))
    return captions


def paint(engine: Janus, groups: list, config: dict, seed: list[int]) -> tuple:
    size = sum(len(g[0]) for g in groups)
    n = size * len(seed)
    codes = torch.empty(n, config['codes'], dtype=torch.long, device='cuda')
    for ids, x in groups:
        cache = None
        z = x.repeat(len(seed), 1, 1)
        generators = [torch.Generator(device='cuda').manual_seed(v + 100 * min(ids)) for v in seed]
        ids = [i + replica * size for replica in range(len(seed)) for i in ids]
        errors = torch.zeros((), dtype=torch.bool, device='cuda')
        for i in range(config['codes']):
            hidden, cache = step(engine, z, cache)
            logits = engine.model.gen_head(hidden)
            conditional, null = logits[::2], logits[1::2]
            logp = (null + config['cfg'] * (conditional-null)) / config['temperature']
            errors |= ~torch.isfinite(logp).all()
            # Common random numbers. -log(Exp(1)) is standard Gumbel noise.
            noise = torch.cat([torch.empty_like(piece).exponential_(generator=gen)
                               for piece, gen in zip(logp.chunk(len(seed)), generators, strict=True)])
            noise.clamp_min_(1e-30).log_()
            token = (logp - noise).argmax(-1)
            codes[ids, i] = token
            z = engine.model.prepare_gen_img_embeds(token.repeat_interleave(2)).float()[:, None, :]
        assert not bool(errors)
    decoded = engine.model.gen_vision_model.decode_code(codes, shape=[n, 8, 24, 24])
    assert torch.isfinite(decoded).all() and decoded.shape == (n, 3, 384, 384)
    rgb = ((decoded.float().permute(0, 2, 3, 1)+1)*127.5).round().clamp_(0, 255)
    return codes.cpu().numpy(), rgb.byte().contiguous().cpu().numpy()


@torch.no_grad()
def main() -> None:
    start = time.monotonic()
    env = os.environ
    root = Path(env['RUN_DIR'])
    cfg = Path('configs/condition')
    config, pilot, prev = [load_json(cfg/(s+'.json')) for s in ('free', 'pilot', 'decisions')]
    shard, total = int(env['SHARD']), int(env['TOTAL'])
    check = env['PHASE'] == 'check'
    assert env['FAMILY'] == 'janus' and torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert 0 <= shard < total == (1 if check else 4)
    fold, replicate = divmod(shard, 2)
    seed = config['seeds'][2*replicate:2*replicate+2]
    assert len(seed) == 2
    label = 'o' + str(fold)
    source = root.parent.parent / prev['run']
    fit = source / prev['fit']
    path = source / f't867_janus_test_fp32_{fold}of4_a1'
    assert digest(fit/'locked.json') == prev['fit_lock']
    for key, val in load_json(fit/'locked.json').items():
        assert digest(fit/key) == val
    original_meta = load_json(path/'meta.json')
    assert prev['source_revision'] == original_meta['revision'] == config['previous']
    for key, val in original_meta['hashes'].items():
        assert digest(cfg/key) == val
    assert load_json(path/'done.json')['weight_hash']
    reference = load_json(path/(label+'.json'))['arms']
    torch.manual_seed(869)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    engine = Janus(pilot)
    verified = verify(engine, 'janus', pilot)
    engine.lm.model.layers.float()
    engine.lm.model.norm.float()
    engine.lm.lm_head.float()
    engine.model.gen_head.float()
    weight = engine.layers[11].self_attn.o_proj.weight
    assert weight_id(weight) == original_meta['weights']['o']
    original = weight.detach().clone()
    rows = targets(config)[:2 if check else 12]
    z, groups = prepare(engine, config, rows)
    write(root, 'meta.json', dict(family='janus', phase=env['PHASE'], shard=shard, total=total,
        revision=env['REV'], torch=torch.__version__, native=env['NATIVE_ID'], verified=verified,
        device=env['DEVICE_ID'], hashes={p.name:digest(p) for p in cfg.glob('*.json')},
        model=pilot['janus'], weight=weight_id(weight), fold=fold, seed=seed, targets=rows,
        lengths=[[ids, v.shape[1]] for ids,v in groups], source=path.name,
        reference=digest(path/(label+'.json')), fit=prev['fit_lock']))
    print('READY', label, seed, [p[0] for p in groups], flush=True)
    with np.load(fit/'axes.npz', allow_pickle=False) as archive:
        axes = {k:torch.from_numpy(archive[k]).cuda() for k in archive.files if k.startswith(label)}
    arms = {k: args for k, *args in conditions(original, label, axes, load_json(fit/'fit.json'),
                                                load_json(cfg/'coverage.json'))}
    keys = ['sham', 'dose0_I'] if check else config['arms']
    data = {}
    for key in keys + ['replay']:
        name = key if key != 'replay' else 'sham'
        n, rank, mode, alpha = arms[name]
        basis = axes[label+n][:,:rank]
        part = (original @ basis) @ basis.T
        try:
            if mode == 'zero':
                weight.zero_()
            elif mode == 'keep':
                weight.copy_(part)
            else:
                weight.copy_(original-alpha*part)
            norm = float((weight-original).double().norm())
            assert abs(norm-reference[name]['norm']) < 1e-5
            assert abs(alpha-reference[name]['alpha']) < 1e-6
            assert name != 'sham' or torch.equal(weight, original)
            captions = describe(engine, z, config)
            codes, rgb = paint(engine, groups, config, seed)
            if key == 'sham':
                initial = (captions, codes, rgb)
            if key == 'replay':
                assert captions == initial[0]
                assert np.array_equal(codes, initial[1]) and np.array_equal(rgb, initial[2])
            else:
                np.savez_compressed(root/(key+'.npz'), rgb=rgb, codes=codes.astype(np.uint16))
                data[key] = dict(captions=captions, areas=[counts(v, config).tolist() for v in rgb],
                                 norm=norm, alpha=alpha)
        finally:
            weight.copy_(original)
            assert torch.equal(weight, original)
        print(label, key, 'restored', round(time.monotonic()-start, 1), flush=True)
    assert weight_id(weight) == original_meta['weights']['o']
    write(root, 'values.json', data)
    write(root, 'done.json', dict(weight_hash=True, replay=True, indices=[r['id'] for r in rows],
          seconds=time.monotonic()-start, peak=torch.cuda.max_memory_allocated(),
          capacity=torch.cuda.get_device_properties(0).total_memory))


if __name__ == '__main__':
    main()
