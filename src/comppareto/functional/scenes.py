"""Crossed counterfactuals with reproducible pixel hashes."""
from __future__ import annotations
import hashlib
from itertools import combinations
import random


def scene(index: int, split: str, config: dict) -> dict:
    from PIL import Image, ImageDraw
    c,j=divmod(index,config['n'])
    kind=config['kinds'][c]
    assert split in ('A','B') and j<16
    seed=config['seed']+index+(0 if split=='A' else 10000)
    rng=random.Random(seed)
    palettes={'red':'#d32625','blue':'#225bdc','green':'#10923d','yellow':'#fdd21d',
              'orange':'#ed7814','purple':'#863cc2','pink':'#f276a8','black':'#181818'}
    shapes=['circle','square','triangle']
    pairs=list(combinations(list(palettes),2))
    random.Random(307+c).shuffle(pairs)
    slot=j+(0 if split=='A' else 16)
    a,b=pairs[slot%len(pairs)]
    s,t=list(combinations(shapes,2))[slot%3]
    if j%2:
        a,b=b,a
    bg=rng.choice(['#ffffff','#f6f6f6','#ececec'])
    radius=rng.randrange(55,75)
    x0,x1=rng.randrange(90,110),rng.randrange(274,294)
    y0,y1=rng.randrange(170,214),rng.randrange(170,214)
    if kind=='count':
        a=list(palettes)[j%8]
        s=(shapes+['diamond'])[(j//8+2*(split=='B')+j%8)%4]
        n=2+int((j//8)==1)
        if split=='B':
            n=5-n
        spots=[(96,100),(288,282),(280,99),(95,286)]
        rng.shuffle(spots)
        spots=[(x+rng.randrange(-16,16),y+rng.randrange(-16,16)) for x,y in spots]
        radius=rng.randrange(39,61)
    images,labels=[],[]
    for e in (0,1):
        img=Image.new('RGB',(384,384),bg)
        dr=ImageDraw.Draw(img)
        def render(x: int,y: int,color: str,shape: str) -> None:
            r=radius
            fill=palettes[color]
            box=(x-r,y-r,x+r,y+r)
            if shape=='triangle':
                dr.polygon([(x,y-r),(x-r,y+r),(x+r,y+r)],fill=fill)
            elif shape=='diamond':
                dr.polygon([(x,y-r),(x-r,y),(x,y+r),(x+r,y)],fill=fill)
            elif shape=='circle':
                dr.ellipse(box,fill=fill)
            else:
                dr.rectangle(box,fill=fill)
        if kind=='count':
            number=n+(e if j%2==0 else 1-e)
            for x,y in spots[:number]:
                render(x,y,a,s)
            text='There are '+{2:'two',3:'three',4:'four'}[number]+f' {a} {s}s.'
        elif kind=='binding':
            left,right=(a,b) if e==0 else (b,a)
            render(x0,y0,left,s)
            render(x1,y1,right,t)
            text=f'A {left} {s} and a {right} {t}.'
        else:
            left,right=((a,s),(b,t)) if not e else ((b,t),(a,s))
            render(x0,y0,*left)
            render(x1,y1,*right)
            text=f'A {left[0]} {left[1]} to the left of a {right[0]} {right[1]}.'
        images.append(img)
        labels.append(text)
    hashes=[hashlib.sha256(im.tobytes()).hexdigest() for im in images]
    assert hashes[0]!=hashes[1] and labels[0]!=labels[1]
    return dict(id=index,split=split,kind=kind,seed=seed,labels=labels,hashes=hashes,images=images)


def contrast(row) -> tuple:
    """Input order is 00,01,10,11. Positive D indicates reduced matching after a change."""
    pos=(row[0]+row[3])/2
    neg=(row[1]+row[2])/2
    return (pos+neg)/2,(pos-neg)/2
