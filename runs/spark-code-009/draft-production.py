"""Paired endpoint measurement against the original production profile."""
from functools import partial
from pathlib import Path
import json
from spark_rsi.engine_code import CodeController,measure_grouped,pair_lock,ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(path):return json.loads(Path(path).read_text())
cfg=read('domains/spark/engine-config.json')
best=read('runs/spark-engine-graphs-zero-002/recommended-engine-profile.json')
if read(r/'draft-api/decision.json')['recommended']!='candidate':
    raise SystemExit('The source candidate did not clear all stages')
m=read(r/'draft-build/builds.json')
tasks=read(r/'workloads.json')['test']
with pair_lock():
    out=r/'draft-production'
    out.mkdir(exist_ok=False)
    with CodeController(cfg,out) as c:
        base=dict(c.baseline)
        assert base=={'parallel':8,'drafts':1,'graphs':1}
        class Arm:
            def apply(self,profile):
                label=profile['build']
                settings={k:v for k,v in profile.items() if k!='build'}
                c.switch(settings,'original' if label=='original' else m[label])
                for host,role in c.nodes:
                    assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==m[label][role]
        a={**base,'build':'original'};b={**best,'build':'candidate'}
        write_json(out/'protocol.json',dict(baseline=a,candidate=b,workload='fixed final audit',repeats=4,tasks=tasks))
        compare_engines(Arm(),cfg,tasks,a,b,out,4,measure=partial(measure_grouped,controller=c,out=out))
