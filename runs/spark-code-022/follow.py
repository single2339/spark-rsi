"""Apply the requested positive-mean rule to the frozen binary and its unchanged training pairs."""
import json,sys,subprocess
from functools import partial
from pathlib import Path
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.engine_code import CodeController,measure_grouped,pair_lock,ssh
from spark_rsi.evolve import gate,write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
tasks=read(r/'workloads.json')
profile=read('runs/spark-code-012/profile.json')
manifest=read(r/'build/builds.json')
manifest['parent']=read('runs/spark-code-008/build/builds.json')['candidate']
for name in ('validation','test'):
    assert all(row['ok'] for row in read(r/f'original-quality-{name}.json'))
def compare(name,reference,split):
    out=r/name
    if (out/'final-health.json').exists():
        return read(out/'decision.json')
    out.mkdir()
    try:
        with pair_lock(),CodeController(cfg,out) as c:
            base={**(c.baseline if reference=='original' else profile),'build':reference}
            trial={**profile,'build':'candidate'}
            class Arm:
                def apply(self,p):
                    label=p['build']
                    c.switch({k:v for k,v in p.items() if k!='build'},'original' if label=='original' else manifest[label])
                    for node,role in c.nodes:
                        assert ssh(node,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==manifest[label][role]
            write_json(out/'protocol.json',dict(reference=base,candidate=trial,builds=manifest,tasks=tasks[split],repeats=4,gate='paired_mean'))
            return compare_engines(Arm(),cfg,tasks[split],base,trial,out,4,measure=partial(measure_grouped,controller=c,out=out))
    finally:
        if (out/'engine-transaction.json').exists():
            subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-022/'+name],check=True)
a,b=([read(r/'api/train'/f'{i}-{arm}.json') for i in range(4)] for arm in ('baseline','candidate'))
train=gate(a,b,0,require_token_sha=True,use_mean_gain=True)
assert train['accept'] and train['mean_gain']==read(r/'api/train/decision.json')['mean_gain']
state=dict(train=train,parent='008',recommended='008')
write_json(r/'result.json',state)
state['validation']=compare('validation','parent','validation')
if state['validation']['accept']:
    state['test']=compare('test','parent','test')
    if state['test']['accept']:state['recommended']='022'
write_json(r/'result.json',state)
state['deployed']=compare('original-audit','original','test')
write_json(r/'result.json',state)
