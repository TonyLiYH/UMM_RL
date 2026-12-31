"""Validate raw hashes, identities, completeness and exact local reanalysis before submission."""
from __future__ import annotations
from pathlib import Path
import subprocess
import sys
import json
from summary import CFG,RAW,RUN,REPORT,collect,digest,load,save

TASK='T867'
WORKER='33750ca365a32bcb6af5625c477d2bd431fd0c97'
FAMILIES=['janus','show']
CONFIG='coverage.json'
SUMMARY='coverage-summary.json'


def verify(ledger: dict) -> None:
    assert not ledger['pending']
    assert len(ledger['attempts'])==5*len(FAMILIES)
    keys=set()
    times={}
    versions=set()
    configs={p.name:digest(p) for p in CFG.glob('*.json')}
    for p in [*CFG.glob('*.json'),*Path('src/comppareto/functional').glob('*.py'),
              REPORT/'first-report.md',Path('scripts')/TASK.lower()/'start.sh']:
        assert p.read_bytes()==subprocess.check_output(['git','show',WORKER+':'+str(p)])
    for job in ledger['attempts']:
        name=job['name']
        d=RAW/name
        m=load(d/'meta.json')
        fin=load(d/'done.json')
        assert load(d/'storage.json')['status']=='pass'
        assert m['verified']=={'show':910,'janus':882}[m['family']]
        assert m['revision']==job['revision']==WORKER
        assert m['hashes']==configs and job['precision']=='fp32'
        assert m['family']==job['family'] and m['phase']==job['phase']
        assert fin['weight_hash'] and fin['peak']<fin['capacity']
        assert fin['indices']==([1] if job['phase']=='check' else list(range(1-m['shard']%2,16,2)))
        assert int(m['device'])==job['card'] and job['exit']==0
        assert (job['host'],job['card'])!=('M',0)
        assert name==f"{TASK.lower()}_{m['family']}_{m['phase']}_fp32_{m['shard']}of{m['total']}_a1"
        keys.add((m['family'],m['phase'],m['shard']))
        times.setdefault((job['host'],job['card']),[]).append((job['start'],job['end']))
        versions.add(m['torch'])
    assert keys=={(f,phase,shard) for f in FAMILIES for phase in ('check','test')
                   for shard in range(1 if phase=='check' else 4)}
    for jobs in times.values():
        jobs.sort()
        assert all(a[1]<=b[0] for a,b in zip(jobs,jobs[1:]))
    artifacts={a['artifact_id']:a for a in ledger['artifacts']}
    assert set(artifacts)=={str(p.relative_to(RAW)) for p in RAW.rglob('*') if p.is_file()}
    for k,a in artifacts.items():
        p=RAW/k
        assert p.stat().st_size==a['bytes'] and digest(p)==a['sha256'],p
    assert ledger['gpu_slot_seconds']==sum(j['seconds'] for j in ledger['attempts'])
    report={f:collect(f) for f in FAMILIES}
    assert report==load(REPORT/SUMMARY)
    metrics=dict(models_complete=len(FAMILIES),restoration=True,diagnostic_only=True,
                 gpu_hours=ledger['gpu_slot_seconds']/3600,verified_files=len(artifacts),
                 attempts=len(keys),failed_attempts={},status='pass')
    save(RUN/'metrics.json',metrics)
    files=[str(p) for folder in [RUN,REPORT] for p in sorted(folder.iterdir())
           if p.is_file() and p.name!='manifest.json' and p.suffix in ['.md','.json','.txt']]
    assert str(REPORT/'result-summary.md') in files
    save(RUN/'manifest.json',dict(schema_version=1,run_id=RUN.name,task_id=TASK,run_kind='diagnostic',
          source_revision='4d4f5f67fc610f3b5b53a27bc9fb7d5b80357b34',execution_revision=WORKER,
          execution_revisions={j['name']:j['revision'] for j in ledger['attempts']},dirty=False,
          config_sha256=configs[CONFIG],config_hashes=configs,gate_failure=None,
          environment=dict(gpu='NVIDIA H20',host='CQ9',offline=True,evaluation='frozen',
                           time_zone='UTC+08:00',torch_versions=','.join(sorted(versions))),
          status='pass',result_files=files,retry=None,failed_attempts={},**ledger))
    print(metrics)


if __name__=='__main__':
    verify(load(Path(sys.argv[1])))
