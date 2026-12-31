"""T869 synthetic evaluation targets and fixed readouts, no fitted classifier."""
from __future__ import annotations

from itertools import combinations
import re

import numpy as np


def targets(config: dict) -> list[dict]:
    rows = []
    for k, pair in enumerate(combinations(range(4), 2)):
        for swap in (0, 1):
            left, right = pair[::(-1 if swap else 1)]
            # Hold shapes fixed inside a pair. Each colour visits both sides.
            s, t = ('circle', 'square') if k % 2 == 0 else ('square', 'circle')
            a, b = config['colors'][left], config['colors'][right]
            rows.append(dict(id=len(rows), pair=k, targets=[left, right], shapes=[s, t],
                             prompt=config['template'].format(a=a, b=b, s=s, t=t)))
    return rows


def pixels(row: dict, config: dict) -> np.ndarray:
    y, x = np.ogrid[:384, :384]
    im = np.full((384, 384, 3), 255, np.uint8)
    for j, (shape, label) in enumerate(zip(row['shapes'], row['targets'], strict=True)):
        dx, dy = x - (96 + j * 192), y - 192
        mask = dx**2 + dy**2 <= 66**2 if shape == 'circle' else np.maximum(abs(dx), abs(dy)) <= 60
        im[mask] = config['rgb'][label]
    return im


def counts(rgb: np.ndarray, config: dict) -> np.ndarray:
    """Return areas by colour and half, using HSV value and relative saturation."""
    assert rgb.dtype == np.uint8 and rgb.shape == (384, 384, 3)
    z = rgb.astype(np.float32) / 255
    r, g, b = z.transpose(2, 0, 1)
    maximum = z.max(-1)
    delta = maximum - z.min(-1)
    valid = (maximum >= config['brightness']) & (delta >= config['chroma'] * maximum)
    d = np.maximum(delta, 1.e-5)
    hue = (60 * np.where(r == maximum, (g-b)/d,
                         np.where(g == maximum, 2+(b-r)/d, 4+(r-g)/d))) % 360
    result = []
    for lo, hi in config['boundaries']:
        inside = ((hue >= lo) & (hue <= hi)) if lo <= hi else ((hue >= lo) | (hue <= hi))
        result.append((valid & inside).reshape(384, 2, 192).sum((0, 2)))
    return np.array(result)


def readout(row: dict, value, task: str, config: dict, threshold: float = .02) -> list[int]:
    left, right = row['targets']
    if task == 'I':
        areas = np.asarray(value)
        assert areas.shape == (4, 2)
        found = areas.sum(1) >= threshold * 384 * 384
        order = areas[left, 0] > areas[left, 1] and areas[right, 1] > areas[right, 0]
    else:
        assert task == 'T'
        words = re.findall('[a-z]+', value.lower())
        found = np.array([c in words for c in config['colors']])
        order = (found[left] and found[right] and
                 words.index(config['colors'][left]) < words.index(config['colors'][right]))
    a, b = found[left], found[right]
    return [int(a), int(b), int(a and b and order), int(found.sum()) - int(a) - int(b)]
