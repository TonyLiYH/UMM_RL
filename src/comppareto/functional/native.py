"""Single-example adapters. Only native, offline libraries in the task register."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from PIL import Image, ImageOps
import numpy as np
import torch
from torch.nn import functional as F


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def inputs(config: dict) -> list:
    root = Path(os.environ['DATA_ROOT'])
    src = root/'micro-split.jsonl'
    assert digest(src) == config['pairs_sha256']
    records = list(map(json.loads, src.read_text().splitlines()))
    assert [r['idx'] for r in records] == list(range(32))
    paths = [f'micro-split-images/{i:03d}.png' for i in range(32)]
    assert all(Path(r['image_path']).name == Path(p).name for r,p in zip(records,paths))
    hashes = [digest(root/p) for p in paths]
    listing = ''.join(f'{h}  {p}\n' for h,p in zip(hashes,paths))
    assert hashlib.sha256(listing.encode()).hexdigest() == config['png_list_sha256']
    assert len(set(hashes)) == len({r['prompt'] for r in records}) == 32
    return [(Image.open(root/p).convert('RGB'), r['prompt']) for p,r in zip(paths,records)]


def chat(text: str) -> list:
    return [dict(role='<|User|>', content=text), dict(role='<|Assistant|>', content='')]


def span(start: int, n: int) -> slice:
    return slice(start, start+n)


def probes(logits: torch.Tensor) -> torch.Tensor:
    return logits.detach().flatten()[:128].float().clone()


class Janus:
    def __init__(self, cfg: dict) -> None:
        sys.path.insert(0, os.environ['LIB_ROOT'])
        from janus.models import MultiModalityCausalLM, VLChatProcessor
        path = Path(os.environ['MODEL_ROOT'])/'assets/Janus-Pro-1B'
        assert digest(path/'pytorch_model.bin') == cfg['janus']['sha256']
        self.proc = VLChatProcessor.from_pretrained(str(path), local_files_only=True)
        self.model = MultiModalityCausalLM.from_pretrained(
            str(path), local_files_only=True, torch_dtype=torch.bfloat16).eval().cuda().requires_grad_(False)
        self.lm = self.model.language_model
        self.layers = self.lm.model.layers
        assert len(self.layers) == 24 and self.lm.config.num_attention_heads == 16

    @torch.no_grad()
    def prepare(self, idx: int, im: Image.Image, caption: str) -> tuple:
        proc = self.proc
        b = proc(conversations=chat('<image_placeholder>\nDescribe this image briefly.'),
                 images=[im], force_batchify=True)
        image = self.model.prepare_inputs_embeds(input_ids=b.input_ids.cuda(),
                 pixel_values=b.pixel_values.cuda().bfloat16(), images_seq_mask=b.images_seq_mask.cuda(),
                 images_emb_mask=b.images_emb_mask.cuda())
        pos = torch.where(b.images_seq_mask[0])[0]
        assert len(pos) == 576 and int(pos[-1]-pos[0]) == 575
        prompt = proc.apply_sft_template_for_multi_turn_prompts(
            conversations=chat(caption), sft_format=proc.sft_format, system_prompt='') + proc.image_start_tag
        tok = proc.tokenizer(prompt,return_offsets_mapping=True)
        ids = tok.input_ids
        lo = prompt.index(caption)
        hi = lo + len(caption)
        keep = [i for i,(a,b) in enumerate(tok.offset_mapping) if a < hi and b > lo]
        k = keep[0]
        words = ids[k:keep[-1]+1]
        assert proc.tokenizer.decode(words).strip() == caption.strip(), (idx, tok.offset_mapping)
        text = self.lm.get_input_embeddings()(torch.tensor([ids], device='cuda'))
        crop = ImageOps.fit(im, (384,384), method=Image.Resampling.BICUBIC)
        x = torch.tensor(np.array(crop), device='cuda').permute(2,0,1).float()/127.5-1
        codes = self.model.gen_vision_model.encode(x[None].bfloat16())[-1][-1].reshape(1,-1).long()
        assert codes.shape[1] == 576
        v = self.model.prepare_gen_img_embeds(codes)
        return image, int(pos[0]), torch.tensor([words],device='cuda'), text, k, codes, v

    def batch(self, data: dict, idx: int, side: str, other: int, t: float) -> tuple:
        _, _, words, _, _, codes, v = data[idx]
        img, start, oth, txt, k, _, _ = data[other]
        if side == 'U':
            n = img.shape[1]
            z = torch.cat([img,self.lm.get_input_embeddings()(words)],1)
            return (z,words,side), {'visual':span(start,576),'caption':span(n,words.numel()),
                                    'U':span(n-1,words.numel())}
        n = txt.shape[1]
        z = torch.cat([txt,v[:,:-1]],1)
        masks = {'prompt':span(k,oth.numel()), 'G':span(n-1,576)}
        for j,name in enumerate(('early','middle','late')):
            masks[name] = span(n-1+192*j,192)
        return (z,codes,side), masks

    def score(self, b: tuple) -> tuple:
        x,target,side = b
        hidden = self.lm.model(inputs_embeds=x, use_cache=False, return_dict=True).last_hidden_state
        if side == 'U':
            logits = self.lm.lm_head(hidden[:,-target.numel()-1:-1])
        else:
            logits = self.model.gen_head(hidden[:,-576:])
        return F.cross_entropy(logits[0].float(),target[0]), probes(logits)


class Show:
    def __init__(self, cfg: dict) -> None:
        sys.path.insert(0, os.environ['LIB_ROOT'])
        from models import WanVAE, Showo2Qwen2_5, omni_attn_mask_naive
        from models.misc import get_text_tokenizer
        from datasets.utils import image_transform, format_sequence_und, format_sequence_gen_qwen2_5
        self.mask = omni_attn_mask_naive
        self.format = {'U':format_sequence_und,'G':format_sequence_gen_qwen2_5}
        self.transform = image_transform
        path = Path(os.environ['MODEL_ROOT'])
        cache = path/'hf_cache/hub/models--showlab--show-o2-1.5B/snapshots'/cfg['show']['revision']
        assert digest(cache/'pytorch_model.bin') == cfg['show']['sha256']
        vae = path/'assets/Wan2.1_VAE.pth'
        assert digest(vae) == '38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981'
        self.vae = WanVAE(vae_pth=str(vae), dtype=torch.float32, device='cuda')
        self.tok,self.ids = get_text_tokenizer('Qwen/Qwen2.5-1.5B-Instruct',add_showo_tokens=True,
                                              return_showo_token_ids=True,llm_name='qwen2_5')
        self.model = Showo2Qwen2_5.from_pretrained(
            str(cache),use_safetensors=False,local_files_only=True).bfloat16().eval().cuda().requires_grad_(False)
        self.layers = self.model.showo.model.layers
        assert len(self.layers) == 28 and self.model.showo.config.num_attention_heads == 12
        self.seed = cfg['seed']

    @torch.no_grad()
    def prepare(self, idx: int, im: Image.Image, caption: str) -> tuple:
        pix = self.transform(im,resolution=432)[None,:,None].cuda().float()
        x = self.vae.sample(pix).squeeze(2)
        assert tuple(x.shape) == (1,16,54,54)
        noise = torch.randn(x.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(self.seed+idx))
        return x,noise,self.tok(caption,add_special_tokens=False).input_ids

    def batch(self, data: dict, idx: int, side: str, other: int, t: float) -> tuple:
        x,noise,_ = data[other if side=='U' else idx]
        words = data[idx if side=='U' else other][2]
        a = [words] if side=='U' else [words,[[],[],[]]]
        ids = [self.ids[key] for key in ['bos_id','eos_id','boi_id','eoi_id']]
        extra = {} if side=='U' else dict(system_token_len=0)
        length = 768
        assert len(words)+734 <= length
        tokens,labels,positions,tm,im = self.format[side](*a,*ids,self.tok.pad_token_id,
                                                        self.ids['img_pad_id'],730,length,**extra)
        off = int(positions[0,0])
        pos = positions[None].cuda()
        mask = self.mask(1,length,pos,'cuda').bfloat16()
        visual = span(off+1,729)
        if side=='U':
            t = 1.
            start = off+731
            assert tokens[start:start+len(words)].tolist()==words
            labels[:start] = -100
            labels[start+len(words):] = -100
            roles = {'U':span(start-1,len(words)), 'caption':span(start,len(words)), 'visual':visual}
        else:
            roles = {'G':visual,'prompt':span(1,len(words))}
        args = dict(text_tokens=tokens[None].cuda(),image_latents=x*t+noise*(1-t),
                    t=torch.tensor([t],device='cuda',dtype=torch.bfloat16),attention_mask=mask,
                    text_masks=tm[None].cuda(),image_masks=im[None].cuda(),
                    text_labels=labels[None].cuda() if side=='U' else None,
                    image_labels=x-noise if side=='G' else None,modality_positions=pos,
                    output_hidden_states=True,max_seq_len=length,device='cuda')
        return (args,side,roles[side]),roles

    def score(self, b: tuple) -> tuple:
        args,side,loc = b
        capture = []
        def collect(_m: Any, _x: tuple, y: torch.Tensor) -> None:
            capture.append(probes(y[0,loc]))
        handle = self.model.diffusion_head_b.register_forward_hook(collect)
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,loss = self.model(**args)
        finally:
            handle.remove()
        return loss.float(), probes(logits[0,loc]) if side=='U' else capture[-1]
