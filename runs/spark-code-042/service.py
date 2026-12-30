"""Blind four-request service reference alongside the source-only speculative diagnostic."""
import json,os,sys,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from spark_rsi import engine_code as code,bench
from spark_rsi.evolve import gate,write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
build=read('runs/spark-code-035/build/builds.json')
arms={'original':build['original'],'035':build['candidate']}
jobs=read(r/'live/tasks.json')
ref=read(r/'live/original-quality.json')
warm=read('runs/spark-code-041/primer.json')
def signatures(rows):return {x['id']:(x['text'],x['engine']['token_sha'],x['finish_reason'],x['usage'],x['ok']) for x in rows}
out=r/'service'
order=[['original','035'],['035','original'],['035','original'],['original','035']]
if not (out/'final-health.json').exists():
    out.mkdir()
    try:
        with code.pair_lock(),code.CodeController(cfg,out) as ctrl:
            bench.preflight(cfg)
            for i,pair in enumerate(order):
                for arm in pair:
                    ctrl.switch(ctrl.baseline if arm=='original' else profile,'original' if arm=='original' else arms[arm])
                    for host,role in ctrl.nodes:assert code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==arms[arm][role]
                    with ThreadPoolExecutor(4) as pool:primer=list(pool.map(lambda q:bench.request_task(cfg,q,time.monotonic()),warm))
                    assert all(x['ok'] and x['finish_reason']=='stop' for x in primer)
                    v=code.measure_grouped(cfg,jobs,cfg['engine_client_policy'],ctrl,out)
                    write_json(out/f'{i}-{arm}.json',v)
                    assert not v['faults'] and signatures(v['rows'])==signatures(ref)
    finally:
        if (out/'engine-transaction.json').exists():subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
data={k:[read(out/f'{i}-{k}.json') for i in range(4)] for k in arms}
stats=gate(data['original'],data['035'],0,require_token_sha=True,use_mean_gain=True)
rps={k:sum(x['metrics']['goodput_rps']*x['metrics']['elapsed_s'] for x in runs)/sum(x['metrics']['elapsed_s'] for x in runs) for k,runs in data.items()}
write_json(out/'result.json',dict(aggregated_rps=rps,ratio=rps['035']/rps['original'],fivefold_rps=5*rps['original'],paired=stats,original_and_parent_outputs_exact=True))
