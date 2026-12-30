import json,subprocess,sys,time
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
from loop import score
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
def call(n,*args):subprocess.run([sys.executable,'-u',str(r/n),*args],check=True)
if not (r/'target-audit/target-summary.json').exists():call('target_audit.py')
call('release.py')
release=read(r/'release-decision.json');active=release['active']
if not release['deployed']:
    cfg=read('domains/spark/engine-config.json')
    prompts=read('runs/spark-solo-002/historical-protocol.json')['independent']
    ref=read('runs/spark-solo-006/release/production-test.json')['rows'][:len(prompts)]
    xs=[]
    with pair_lock():
        bench.preflight(cfg)
        for j in [0,0,1,2,0,1,2]:
            q=dict(id=str(j),prompt=prompts[j],expected='',check='exact',max_tokens=768)
            x=bench.request_task(cfg,q,time.monotonic());y=ref[j]
            assert all(x[k]==y[k] for k in ('text','usage','finish_reason')) and x['engine']['token_sha']==y['engine']['token_sha']
            xs.append(x)
        write_json(r/'retained-service.json',dict(**score(xs[1:]),rows=xs[1:]))
call('health.py',str(r.parent/('spark-'+active)/'release'))
call('record.py')
