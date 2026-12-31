"""CQ9 read-only export of T870 cjob receipts and hashes for completed attempts."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

home=Path('/group/40275/yihangli')
out=home/'experiments/umm-pt/runs/ummfd-1231-d81'
hosts=dict(F='8b1d81c89f83d4d4019f93a9170a251d',M='8b1d811c9ecb3017019ecf214dea051d',
           H='8b1d81ea9f6a62c2019f7ed61d0c2698')


def info(path):
    b=path.read_bytes()
    assert b,path
    return dict(artifact_id=str(path.relative_to(out)),kind=path.suffix[1:],
                canonical_uri=str(path),sha256=sha256(b).hexdigest(),bytes=len(b))


def check(slot):
    host,family,phase,prec,j,n,card,revision,name=slot.read_text().split()
    assert name==slot.stem and name.startswith(f't870_{family}_{phase}_{prec}_{j}of{n}_')
    launch=home/'runtime/cjobs'/hosts[host]/name
    log=launch/(launch/'.latest').read_text().strip()/(name+'.log')
    data=log.read_bytes()
    text=data.decode(errors='replace')
    times=re.findall(r'^\[cjob\] (?:START|END) (.+? CST 20\d\d)',text,re.M)
    if len(times)<2:
        return name,[]
    assert len(times)==2
    start,end=[datetime.strptime(t.replace(' CST ',' '),'%a %b %d %H:%M:%S %Y') for t in times]
    code=int(re.findall(r'\[cjob\] END [^\n]*exit=(\d+)',text)[-1])
    seconds=int((end-start).total_seconds())
    assert seconds>=0
    folder=out/name
    files=sorted(folder.glob('*'))
    num=0
    if not code:
        meta=json.loads((folder/'meta.json').read_text())
        done=json.loads((folder/'done.json').read_text())
        assert meta['revision']==revision and done['weight_hash']
        assert str(meta['device'])==card
        num=len(done['indices'])
        assert num==(2 if phase=="check" else 12)
    row=dict(name=name,host=host,card=int(card),family=family,phase=phase,precision=prec,
             revision=revision,start=start.isoformat(),end=end.isoformat(),seconds=seconds,
             exit=code,observations=num,log=str(log),sha256=sha256(data).hexdigest())
    return row,files+[slot]


def export():
    with ThreadPoolExecutor(max_workers=6) as pool:
        reads=list(pool.map(check,sorted(out.glob('t870_*.slot'))))
        attempts=[a for a,_ in reads if isinstance(a,dict)]
        pending=[a for a,_ in reads if isinstance(a,str)]
        evidence=list(pool.map(info,sorted(p for _,files in reads for p in files)))
    return dict(attempts=attempts,pending=pending,artifacts=evidence,gpu_slot_seconds=sum(a['seconds'] for a in attempts))


if __name__=='__main__':
    json.dump(export(),sys.stdout,indent=1)
