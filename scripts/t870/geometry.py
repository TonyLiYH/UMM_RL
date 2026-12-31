"""Fixed T870 joint targets and box diagnostics."""
import re
import numpy as np


def masks(rgb, config):
    assert rgb.dtype == np.uint8 and rgb.shape == (384,384,3)
    z = rgb.astype(np.float32)/255
    r,g,b = z.transpose(2,0,1)
    maximum = z.max(-1)
    delta = maximum-z.min(-1)
    valid = (maximum >= config['brightness']) & (delta >= config['chroma']*maximum)
    d = np.maximum(delta, 1.e-5)
    hue = (60*np.where(r == maximum, (g-b)/d, np.where(g == maximum, 2+(b-r)/d, 4+(r-g)/d)))%360
    for lo,hi in config['boundaries']:
        inside = ((hue>=lo)&(hue<=hi)) if lo<=hi else ((hue>=lo)|(hue<=hi))
        yield valid & inside


def measure(mask, shape, side):
    y,x = np.nonzero(mask)
    color = len(x) >= mask.size*.02
    if not color:
        return dict(color=0, ratio=0., fill=0., placed=False, shape=False)
    x0,x1 = np.quantile(x,[.01,.99],method='nearest').tolist()
    y0,y1 = np.quantile(y,[.01,.99],method='nearest').tolist()
    box = mask[y0:y1+1, x0:x1+1]
    ratio = min(box.shape)/max(box.shape)
    fill = float(box.mean())
    placed = ((x0+x1 < 384) == (side == 0)) and min(x0,y0)>0 and max(x1,y1)<383
    ok = (.69<=fill<=.89) if shape=='circle' else (fill>=.90)
    return dict(color=1, ratio=ratio, fill=fill, placed=placed, shape=ok, box=[x0,x1,y0,y1])


def assess(rgb,row,config):
    colors = list(masks(rgb,config))
    areas = [v.reshape(384,2,192).sum((0,2)).tolist() for v in colors]
    return areas, [measure(colors[c],s,j) for j,(c,s) in enumerate(zip(row['targets'],row['shapes']))]


def image_readout(stats, aspect):
    present = [(v['placed'] and v['ratio']>=aspect and v['shape']) for v in stats]
    return [int(present[0]),int(present[1]),int(all(present)),sum(v['color'] for v in stats)]


def text_readout(row,text,config):
    words = re.findall('[a-z]+',text.lower())
    colors = [config['colors'][i] for i in row['targets']]
    tokens = list(zip(words,words[1:]))
    patterns = list(zip(colors,row['shapes']))
    hits = [int(t in tokens) for t in patterns]
    if all(hits) and tokens.index(patterns[0])>tokens.index(patterns[1]):
        hits = [0,0]
    return hits+[int(all(hits)),sum(c in words for c in colors)]
