"""Exploratory paired rank comparisons. Verify all reference files against T867."""
from pathlib import Path
import sys

import numpy as np

from summary import CFG, RAW, REPORT, digest, load


def check_reference(source):
    checked = 0
    largest = 0.
    for shard in range(4):
        path = RAW / f't868_janus_test_fp32_{shard}of4_a1'
        meta = load(path / 'meta.json')
        original = source / meta['source'] / (meta['label'] + '.json')
        assert digest(original) == meta['reference']
        obj = load(original)
        predictions = load(path / 'decisions.json')
        assert set(predictions) == set(obj['arms'])
        for arm, scores in predictions.items():
            ref = obj['arms'][arm]['loss']
            assert set(scores) == set(ref)
            for k, records in scores.items():
                for row, val in zip(records, ref[k], strict=True):
                    assert np.isfinite(row['loss'])
                    largest = max(largest, abs(row['loss'] - val))
                    checked += 1
    assert checked == 3840 and largest <= load(CFG / 'decisions.json')['atol']
    return checked, largest


def run(source):
    checked, largest = check_reference(source)
    cfg = load(CFG / 'decisions.json')
    ix = np.random.default_rng(cfg['seed']).integers(8, size=(cfg['draws'], 8))
    lines = ['# T868　保留方向数与原正确位置', '',
             '补充分析，读取损失后提出。每格按位置合计。最后一列比较只保留本任务 16 维与置零的原正确位置保留率，单位为百分点。按图对配对重抽。不得将同一图的所有位置当作独立样本。', '',
             f'核对 T867 的四个原始文件摘要。{checked} 次干预后目标损失重放的最大绝对误差为 {largest:.3g}。每组另外重放基线。', '',
             '|位置与任务|原正确 / 总数|置零仍正确|8 维|16 维|32 维|16 维相对置零［95% 区间］|',
             '|---|---|---:|---:|---:|---:|---:|']
    for label, data in load(REPORT / 'decision-summary.json').items():
        arms = data['arms']
        t = label[-1]
        a, b = arms['keep16_' + t], arms['zero']
        c, lost = np.array(a['per_pair']).T[1:3]
        saved = np.array(b['per_pair']).T[2] - lost
        denom = c[ix].sum(1)
        valid = denom > 0
        delta = '无原正确位置'
        if c.sum() and valid.any():
            d = saved[ix].sum(1)[valid] * 100 / denom[valid]
            lo, hi = np.quantile(d, [.025, .975])
            delta = f'{100*saved.sum()/c.sum():+.2f} [{lo:+.2f}, {hi:+.2f}]'
        counts = '|'.join(str(arms[f'keep{r}_{t}']['retained']) for r in [8, 16, 32])
        lines.append(f"|{label}|{a['correct']} / {a['n']}|{b['retained']}|{counts}|{delta}|")
    (REPORT / 'rank-check.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
