"""Exercise normal service admission with greedy and sampled requests in the same group."""
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from spark_rsi import bench, engine_code as code
from spark_rsi.evolve import write_json

r=Path(__file__).parent
read=lambda path: json.loads(path.read_text())
cfg=read(Path('domains/spark/engine-config.json'))
profile=read(Path('domains/spark/patches/grouped-gather-adaptive-draft/profile.json'))
tasks=read(r/'workloads.json')['regression']
out=r/'mixed'
out.mkdir()
temps=dict(zip([t['prompt'] for t in tasks],[0,0.5,0,0.5],strict=True))
http=bench.http_json
def sampling_http(url,body=None,timeout=60):
    if body and body.get('stream') and body.get('messages'):
        prompt=body['messages'][0]['content']
        body={**body,'temperature':temps[prompt],'seed':167}
    return http(url,body,timeout)
bench.http_json=sampling_http
arms={'023':read(r.with_name('spark-code-023')/'build/builds.json')['candidate'],
      '035':read(r/'build/builds.json')['candidate']}
write_json(out/'protocol.json',dict(arms=arms,tasks=tasks,temperatures=list(temps.values()),seed=167,profile=profile))
try:
    with code.pair_lock(),code.CodeController(cfg,out) as ctrl:
        bench.preflight(cfg)
        for tag,hashes in arms.items():
            ctrl.switch(profile,hashes)
            for host,role in ctrl.nodes:
                assert code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==hashes[role]
            before=code.grouped_dispatch(ctrl.nodes)
            start=threading.Barrier(4)
            def call(task):
                start.wait(timeout=10)
                return bench.request_task(cfg,task,time.monotonic())
            with ThreadPoolExecutor(4) as pool:
                results=list(pool.map(call,tasks))
            after=code.grouped_dispatch(ctrl.nodes)
            groups={k:after[k][len(before[k]):] for k in before}
            write_json(out/(tag+'.json'),dict(rows=results,groups=groups))
            assert groups['head']==groups['worker'] and len(groups['head'])==1 and groups['head'][0]['group_prefill']==4,groups
finally:
    subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
def signatures(tag):
    rows=read(out/(tag+'.json'))['rows']
    assert all(row.get('finish_reason')=='stop' and row['engine']['token_sha'] for row in rows),rows
    return [(row['id'],row['text'],row['engine']['token_sha'],row['usage'],row['ok']) for row in rows]
assert signatures('023')==signatures('035')
write_json(out/'result.json',dict(correct_and_identical=sum(x[-1] for x in signatures('035')),identical=4,
                                 stop=4,temperatures=list(temps.values()),seed=167))
