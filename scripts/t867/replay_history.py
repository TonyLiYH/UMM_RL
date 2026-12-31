"""Optional, independent baseline comparison against verified T821 per-token evidence."""
from pathlib import Path
import json
import hashlib
import statistics


def replay(family: str, old: Path, new: Path) -> dict:
    rows = json.loads((old/'manifest.json').read_text())['artifacts']
    digests = {x['artifact_id']:x['sha256'] for x in rows}
    baseline = json.loads((new/'baseline.json').read_text())
    err=[]
    for i in range(16):
        key=f't821_{family}_test_fp32_1of3_a1/pair-{i:03d}.json'
        data=(old/'artifacts/raw'/key).read_bytes()
        assert hashlib.sha256(data).hexdigest()==digests[key]
        raw=json.loads(data)
        for t,side in [('T','U'),('I','G')]:
            vals=[statistics.mean(q[c['start']:]) for c in raw['cells'] if c['side']==side for q in c['base']]
            err.extend(abs(a-b) for a,b in zip(vals,baseline[str(i)+t],strict=True))
    return dict(family=family,max_error=max(err),count=len(err))


if __name__=='__main__':
    import sys
    old=Path(sys.argv[1])
    for d in sorted(Path('runs/ummfd-1231-d78/artifacts/raw').glob('t867_*_check_*_a1')):
        print(replay(d.name.split('_')[1],old,d))
