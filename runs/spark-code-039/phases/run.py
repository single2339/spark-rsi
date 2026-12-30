"""Compare real four-request jobs with and without CUDA software tracing."""
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from spark_rsi.bench import preflight
from spark_rsi.engine_code import CodeController, pair_lock, ssh
from spark_rsi.evolve import write_json

r = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
def read(path): return json.loads(Path(path).read_text())

cfg = read('domains/spark/engine-config.json')
profile = read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
digest = read(r/'trace-build.json')['sha256']
train = read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]
transfer = read('runs/spark-code-034/independent-input.json')
jobs, expected = [], {}
for batch, inputs in enumerate([train]*3 + [transfer]*3):
    assert len(inputs) == 4
    for slot, q in enumerate(inputs):
        name = f'g{batch}-q{slot}'
        jobs.append(dict(name=name, prompt=q['prompt'], max_tokens=q['max_tokens']))
        expected[name] = q['oracle']

for arm in (sys.argv[2:] or ('reference','trace')):
    assert arm in ('reference','trace')
    out = r/arm
    if (out/'capture.json').exists(): continue
    out.mkdir(exist_ok=True)
    try:
        with pair_lock():
            preflight(cfg)
            with CodeController(cfg,out) as ctrl:
                ctrl.phase, ctrl.current = 'changing', None
                ctrl.journal()
                for h, role in ctrl.nodes: ctrl.remote(h,role,'stop')
                for h, role in ctrl.nodes:
                    ctrl.remote(h,role,'prepare',phase_profile=True,requests=jobs,profile=profile,
                                inflight=4,binary=digest,cuda_timeline=arm=='trace',native_timing=True)
                for h, role in reversed(ctrl.nodes): ctrl.remote(h,role,'start')
                def collect(node):
                    host, role = node
                    exit_code = ssh(host,'docker wait dsv41-1017-exl3-tf',timeout=480).strip()
                    log = ssh(host,'docker logs dsv41-1017-exl3-tf 2>&1')
                    (out/(role+'.log')).write_text(log)
                    assert exit_code=='0',(role,exit_code,log[-1500:])
                    def records(key):
                        return [json.loads(line[line.index('{'):]) for line in log.splitlines() if '"'+key+'":' in line]
                    timings = []
                    if role=='head':
                        replies = records('reply')
                        assert len(replies)==24 and {x['name']:x['reply'] for x in replies}==expected
                        assert all(x['reason']=='stop' for x in replies)
                        timings = records('rsi_batch_finished')
                        assert [x['rsi_batch_finished'] for x in timings]==list(range(1,7))
                    if arm=='trace':
                        sql = out/(role+'.sqlite')
                        with sql.open('wb') as f:
                            command = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',host]
                            status = subprocess.run(command+[f'cat .local/state/spark-rsi/{ctrl.token}/timeline/kernels.sqlite'],stdout=f)
                            if status.returncode:
                                f.seek(0); f.truncate()
                                subprocess.run(command+['docker cp dsv41-1017-exl3-tf:/rsi-timeline/kernels.sqlite - | tar -xO'],stdout=f,check=True)
                        with sqlite3.connect(sql) as db:
                            assert db.execute('SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0]>0
                    return role, timings
                with ThreadPoolExecutor(2) as pool: result = dict(pool.map(collect,ctrl.nodes))
    finally:
        if (out/'engine-transaction.json').exists():
            subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
    write_json(out/'capture.json',dict(batch_ms=[x['elapsed_ms'] for x in result['head']],gold_answers=24,lane_sha256=digest))
