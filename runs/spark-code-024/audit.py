from functools import partial
from pathlib import Path
import json,subprocess,sys
from spark_rsi.engine_code import CodeController,measure_grouped,pair_lock,ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json
r=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
decision=read(r/'api/decision.json')
assert decision['status']=='restored'
version=r.name.rsplit('-',1)[-1] if decision['recommended']=='candidate' else '023'
if len(sys.argv)>2 and sys.argv[2]=='candidate-diagnostic':
    version=r.name.rsplit('-',1)[-1]
manifest=read('runs/spark-code-'+version+'/build/builds.json')
cfg=read('domains/spark/engine-config.json')
tasks=read(r/'workloads.json')['test']
profile=read('domains/spark/patches/grouped-gather-adaptive-draft/profile.json')
out=r/'original-audit';out.mkdir()
try:
    with pair_lock(), CodeController(cfg,out) as c:
        class Arm:
            def apply(self,p):
                label=p['build']
                c.switch({k:v for k,v in p.items() if k!='build'},'original' if label=='original' else manifest[label])
                for host,role in c.nodes:
                    assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==manifest[label][role]
        write_json(out/'protocol.json',dict(version=version,eligible=decision['recommended']=='candidate',original=c.baseline,candidate=profile,tasks=tasks,repeats=4))
        compare_engines(Arm(),cfg,tasks,{**c.baseline,'build':'original'},{**profile,'build':'candidate'},out,4,measure=partial(measure_grouped,controller=c,out=out))
finally:
    if (out/'engine-transaction.json').exists():
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../'+r.name+'/original-audit'],check=True)
