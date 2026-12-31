import json
from pathlib import Path

import numpy as np

from comppareto.functional.free_facts import targets, pixels, counts, readout

CFG = json.loads((Path(__file__).resolve().parents[2] / 'configs/condition/free.json').read_text())


def test_balanced():
    rows = targets(CFG)
    assert len(rows) == len({r['prompt'] for r in rows}) == 12
    assert [r['shapes'][0] for r in rows].count('circle') == 6
    assert all(rows[j]['targets'] == rows[j+1]['targets'][::-1] for j in range(0, 12, 2))


def test_order_and_no_color():
    for row in targets(CFG):
        x = pixels(row, CFG)
        assert readout(row, counts(x, CFG), 'I', CFG) == [1,1,1,0]
        assert readout(row, counts(x[:, ::-1], CFG), 'I', CFG) == [1,1,0,0]
        assert readout(row, counts(np.full_like(x, 110), CFG), 'I', CFG) == [0,0,0,0]
        assert readout(row, row['prompt'], 'T', CFG) == [1,1,1,0]
    assert readout(targets(CFG)[0], 'GREEN, blue, reddest.', 'T', CFG) == [0,1,0,1]
