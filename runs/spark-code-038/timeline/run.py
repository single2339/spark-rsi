"""Collect unprivileged CUDA kernel timestamps on the actual lane binaries."""
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.bench import preflight
from spark_rsi.engine_code import CodeController,pair_lock,ssh
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(p): return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
arms=read(r.parent/'arm-hashes.json')
source=read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]
jobs=[{k:q[k] for k in ('name','prompt','max_tokens')} for q in source]
oracle={q['name']:q['oracle'] for q in source}
def remote(host,cmd,**kwargs):
    return subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',host,cmd],check=True,**kwargs)
for arm in ('parallel','serial'):
    out=r/arm
    if (out/'capture.json').exists():continue
    out.mkdir()
    digest=arms[arm]['worker']
    assert len(digest)==64 and set(digest)<=set('0123456789abcdef')
    dest=f'.local/state/spark-rsi/builds/{digest}'
    file=dest+'/tf-dsv41-lanes'
    head,worker=cfg['hosts']
    # Use the exact already tested worker executable as the native lane runner on both ranks.
    with tempfile.TemporaryFile() as f:
        remote(worker,'cat '+file,stdout=f); f.seek(0)
        assert hashlib.file_digest(f,'sha256').hexdigest()==digest
        f.seek(0)
        remote(head,f'umask 077; mkdir -p {dest} && t=$(mktemp {dest}/lane.XXXXXXXX) && cat > "$t" && test "$(sha256sum < "$t" | cut -d" " -f1)" = {digest} && chmod 0555 "$t" && mv "$t" {file}',stdin=f)
    write_json(out/'protocol.json',dict(arm=arm,profile=profile,jobs=jobs,lane_sha256=digest))
    try:
        with pair_lock(), CodeController(cfg,out) as ctrl:
            preflight(cfg)
            ctrl.phase,ctrl.current='changing',None
            ctrl.journal()
            for h,role in ctrl.nodes:ctrl.remote(h,role,'stop')
            for h,role in ctrl.nodes:ctrl.remote(h,role,'prepare',phase_profile=True,requests=jobs,profile=profile,inflight=4,binary=digest,cuda_timeline=True)
            for h,role in reversed(ctrl.nodes):ctrl.remote(h,role,'start')
            def collect(node):
                h,role=node
                code=ssh(h,'docker wait dsv41-1017-exl3-tf',timeout=420).strip()
                log=ssh(h,'docker logs dsv41-1017-exl3-tf 2>&1')
                (out/(role+'.log')).write_text(log)
                assert code=='0',(role,code,log[-750:])
                rec=[json.loads(x[x.index('{"rsi_cohorts":'):]) for x in log.splitlines() if '{"rsi_cohorts":' in x]
                assert len(rec)==1 and rec[0]['layers']>0 and rec[0]['rsi_cohorts']==arm,(role,rec)
                if role=='head':
                    rows=[json.loads(x[x.index('{'):]) for x in log.splitlines() if '"reply":' in x]
                    assert len(rows)==4 and all(x['reason']=='stop' and x['reply']==oracle[x['name']] for x in rows)
                sql=out/(role+'.sqlite')
                with sql.open('wb') as f:
                    try:
                        remote(h,f'cat .local/state/spark-rsi/{ctrl.token}/timeline/kernels.sqlite',stdout=f)
                    except subprocess.CalledProcessError:
                        f.seek(0); f.truncate()
                        remote(h,'docker cp dsv41-1017-exl3-tf:/rsi-timeline/kernels.sqlite - | tar -xO',stdout=f)
                with sql.open('rb') as f: assert f.read(16)==b'SQLite format 3\0'
                with sqlite3.connect(sql) as db:
                    assert db.execute('SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]>0
                return role,rec[0]
            with ThreadPoolExecutor(2) as pool: results=dict(pool.map(collect,ctrl.nodes))
    finally:
        if (out/'engine-transaction.json').exists():
            subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
    write_json(out/'capture.json',dict(ranks=results,exact_answers=4))
