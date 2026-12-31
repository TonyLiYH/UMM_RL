import json
import importlib.util
from pathlib import Path
import numpy as np
from comppareto.functional.free_facts import targets, pixels,counts

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('geometry', root/'scripts/t870/geometry.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
cfg = json.loads((root/'configs/condition/free.json').read_text())


def test_correct_and_swapped():
    for row in targets(cfg):
        img = pixels(row,cfg)
        area, values = g.assess(img,row,cfg)
        assert np.array_equal(area,counts(img,cfg))
        assert g.image_readout(values,.8) == [1,1,1,2]
        assert g.image_readout(g.assess(img[:,::-1],row,cfg)[1],.8) == [0,0,0,2]
        assert g.text_readout(row,row['prompt'],cfg)==[1,1,1,2]


def test_reject_wrong_shape_or_aspect_and_order():
    row = targets(cfg)[0]
    wrong = dict(row,shapes=row['shapes'][::-1])
    assert g.image_readout(g.assess(pixels(wrong,cfg),row,cfg)[1],.8) == [0,0,0,2]
    img = pixels(row,cfg)
    img[:,290:] = 255
    assert g.image_readout(g.assess(img,row,cfg)[1],.8) == [1,0,0,2]
    assert g.text_readout(row,'A green square and a red circle',cfg) == [0,0,0,2]
