from functools import partial
from pathlib import Path
import json,subprocess,sys
from spark_rsi.engine_code import CodeController,measure_grouped,pair_lock,ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def load(p):return json.loads(Path(p).read_text())
def restore(out):
    if (out/'engine-transaction.json').exists():
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-022/'+out.name],check=True)
if __name__=='__main__':
    cfg=load('domains/spark/engine-config.json')
    old=Path('runs/spark-code-008/build/builds.json')
    out=r/'api'
    if not (out/'final-health.json').exists():
        try:
            subprocess.run([sys.executable,'-m','spark_rsi.engine_code','compare','--profile','runs/spark-code-012/profile.json','--builds',str(r/'build/builds.json'),'--parent-builds',str(old),'--tasks',str(r/'workloads.json'),'--repeats','4','--out',str(out)],check=True)
        finally:restore(out)
    gate=load(out/'decision.json')
    assert gate['status']=='restored' and 'mean_gain' in gate['train'],gate
    out=r/'deployed-test'
    m=load(r/'build/builds.json');tasks=load(r/'workloads.json')['test']
    try:
        out.mkdir()
        with pair_lock(), CodeController(cfg,out) as c:
            a={**c.baseline,'build':'original'}
            b={**load('runs/spark-code-012/profile.json'),'build':'candidate'}
            class Arm:
                def apply(self,p):
                    arm=p['build']
                    c.switch({k:v for k,v in p.items() if k!='build'},'original' if arm=='original' else m[arm])
                    for host,role in c.nodes:
                        assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==m[arm][role]
            write_json(out/'protocol.json',dict(original=a,candidate=b,builds=m,tasks=tasks,repeats=4))
            compare_engines(Arm(),cfg,tasks,a,b,out,4,measure=partial(measure_grouped,controller=c,out=out))
    finally:restore(out)
