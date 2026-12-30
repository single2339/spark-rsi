"""Retest the previously promoted service on the four fixed, new research-style requests."""
from pathlib import Path
from functools import partial
import json,subprocess,sys
from spark_rsi.engine_code import CodeController,measure_grouped,pair_lock,ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
m=read('runs/spark-code-008/build/builds.json')
best=read('runs/spark-engine-graphs-zero-002/recommended-engine-profile.json')
tasks=read(r/'research.json')
out=r/'research-endpoint'
out.mkdir()
try:
    with pair_lock(), CodeController(cfg,out) as c:
        base=dict(c.baseline)
        assert base=={'parallel':8,'drafts':1,'graphs':1}
        class Arm:
            def apply(self,p):
                arm=p['build']
                c.switch({k:v for k,v in p.items() if k!='build'},'original' if arm=='original' else m[arm])
                for node,role in c.nodes:
                    assert ssh(node,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==m[arm][role]
        a={**base,'build':'original'};b={**best,'build':'candidate'}
        write_json(out/'protocol.json',dict(original=a,promoted=b,hashes=m,repeats=4,tasks=tasks,policy=cfg['engine_client_policy']))
        compare_engines(Arm(),cfg,tasks,a,b,out,4,measure=partial(measure_grouped,controller=c,out=out))
finally:
    if (out/'engine-transaction.json').exists():
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-021/research-endpoint'],check=True)
