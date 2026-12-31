"""Apply the T870 box readout to T869 raw draws. Keep their estimates separate."""
from pathlib import Path
import sys

import numpy as np

from geometry import assess, image_readout
from summary import REPORT, CFG, RAW, load, save, digest, targets, metrics


def run(folder: Path, replay: bool):
    config = load(CFG/'free.json')
    rows = targets(config)
    refs = {a['artifact_id']:a['sha256'] for a in load(folder/'manifest.json')['artifacts']}
    data = {}
    checked = 0
    for h in [0,1]:
        by_arm = {k:[] for k in config['arms']}
        for j in [2*h,2*h+1]:
            name = f't869_janus_test_fp32_{j}of4_a1'
            root = folder/'artifacts/raw'/name
            for filename in ['meta.json','values.json']+[k+'.npz' for k in by_arm]:
                assert refs[name+'/'+filename] == digest(root/filename)
            assert load(root/'meta.json')['targets'] == rows
            val = load(root/'values.json')
            if replay:
                new = load(RAW/name.replace('t869','t870')/'values.json')
                for key in by_arm:
                    assert val[key]['captions'] == new[key]['captions']
                    assert abs(val[key]['norm'] - new[key]['norm']) < .00001
                    checked += len(rows)
            for arm in by_arm:
                with np.load(root/(arm+'.npz'), allow_pickle=False) as f:
                    reader = [assess(im,row,config) for im,row in zip(f['rgb'],rows,strict=True)]
                assert val[arm]['areas'] == [r[0] for r in reader]
                by_arm[arm].append([image_readout(b,.80) for a,b in reader])
        data[str(h)] = {arm:metrics(np.array(by_arm['sham']),np.array(vals))
                        for arm,vals in by_arm.items()}
    save(REPORT/'earlier-geometry.json', data)
    print('checked deterministic text replays',checked)
    for fold,d in data.items():
        print(fold,[(k,v['right'],v['lost'],v['ordered']) for k,v in d.items()])


if __name__ == '__main__':
    run(Path(sys.argv[1]),'--replay' in sys.argv)
