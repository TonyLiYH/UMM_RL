"""Review grid from decoded RGB arrays. Store visual labels before revealing arms."""
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np

from comppareto.functional.free_facts import targets

run = Path('runs/ummfd-1231-d80/artifacts')
cfg = json.loads(Path('configs/condition/free.json').read_text())
sel = cfg['blind']
rows = targets(cfg)
root = run/'raw'/("t869_janus_test_fp32_%dof4_a1" % sel['shard'])
cases = [(i, k) for i in sel['ids'] for k in sel['arms']]
random.Random(86191231).shuffle(cases)
review = Path('reports/T869/blind-labels.json')


def panels():
    tiles = []
    for j, (i, key) in enumerate(cases):
        with np.load(root/(key+'.npz'), allow_pickle=False) as f:
            tiles.append(f['rgb'][i])
        row = rows[i]
        print(j+1, ' | '.join(cfg['colors'][c]+' '+s for c,s in zip(row['targets'], row['shapes'])))
    assert len(tiles) == 16
    sheet = np.vstack([np.hstack(tiles[j:j+4]) for j in range(0, 16, 4)])
    command = ['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1536x1536',
               '-i','pipe:0','-frames:v','1','-y',str(run/'review.png')]
    subprocess.run(command, input=sheet.tobytes(), check=True)


def reveal():
    labels = json.loads(review.read_text())
    assert len(labels) == len(cases)
    table = ['# T869　匿名样本核查', '',
             '在读取组名和总分前，以固定次序看 16 幅解码图。检查是否恰好为一个圆和一个正方形，形状的左右位置，以及颜色与形状是否全部摆对。模糊或额外图形按失败处理。研究助手单次目视核查，未独立复评。', '',
             '|编号|场景|干预|形状数量|形状顺序|完整命中|观察|','|---|---|---|---|---|---|---|']
    for j, ((i, arm), (shape, order, exact, note)) in enumerate(zip(cases, labels)):
        assert 0 <= exact <= order <= shape <= 1
        table.append(f'|{j+1}|{i}|{arm}|{shape}|{order}|{exact}|{note}|')
    print(*table, sep='\n')
    Path('reports/T869/blind-result.md').write_text('\n'.join(table)+'\n')


if __name__ == '__main__':
    {'panels':panels, 'reveal':reveal}[sys.argv[1]]()
