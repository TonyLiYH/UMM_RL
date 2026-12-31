"""Verify provenance independent of the workers and compare masks with T869 inspection."""
from pathlib import Path
import re
import sys

from summary import CFG, RAW, REPORT, load, digest


def verify(root: Path, original: Path) -> None:
    config = load(CFG/'free.json')
    prev = load(CFG/'decisions.json')
    fit = root/prev['fit']
    assert digest(fit/'locked.json') == prev['fit_lock']
    for file, expected in load(fit/'locked.json').items():
        assert digest(fit/file) == expected
    arms = 0
    for i in range(4):
        h = i//2
        x = RAW/f't870_janus_test_fp32_{i}of4_a1'
        m = load(x/'meta.json')
        r = root/f't867_janus_test_fp32_{h}of4_a1'
        file = r/f'o{h}.json'
        assert m['reference'] == digest(file) and m['source'] == r.name
        assert load(r/'meta.json')['revision'] == config['previous']
        frozen = load(file)['arms']
        executed = load(x/'values.json')
        assert list(executed) == config['arms']
        for k,z in executed.items():
            assert abs(frozen[k]['norm'] - z['norm']) < .00001
            assert abs(frozen[k]['alpha'] - z['alpha']) < .000001
            arms += 1
    assert arms == 48
    cases = []
    old = load(REPORT/'earlier-geometry.json')['0']
    for line in (original/'blind-result.md').read_text().splitlines():
        if not re.match(r'^\|[0-9]+\|',line):
            continue
        _, j, scene, key, _, _, exact, *_ = line.split('|')
        geom = old[key]['values'][0][int(scene)][2]
        cases.append((j, int(exact), geom))
    assert len(cases) == 16
    print('verified',arms,'previous blinded agreement',sum(u==v for j,u,v in cases),'of',len(cases))
    print('previous disagreements',[(j,u,v) for j,u,v in cases if u!=v])


if __name__ == '__main__':
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
