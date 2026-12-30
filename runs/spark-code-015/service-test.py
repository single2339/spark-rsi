"""Paired native endpoint audit. All three builds are named by content hashes."""
from pathlib import Path
from functools import partial
import json,subprocess,sys
from spark_rsi.engine_code import CodeController, measure_grouped, pair_lock, ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def command(*args):subprocess.run([sys.executable,*map(str,args)],check=True)
def restore(out):
    if (out/'engine-transaction.json').exists():command('runs/spark-code-009/verify_restore.py','../spark-code-015/'+out.name)
def audit(reference):
    cfg=read('domains/spark/engine-config.json')
    candidate=read(r/'profile.json');m=read(r/'build/builds.json')
    m['parent']=read('runs/spark-code-008/build/builds.json')['candidate']
    m['wide']=read('runs/spark-code-014/build/builds.json')['candidate']
    parent=read('runs/spark-code-012/profile.json')
    split='validation' if reference=='wide' else 'test'
    out=r/(reference+'-'+split)
    try:
        with pair_lock():
            out.mkdir()
            with CodeController(cfg,out) as ctrl:
                b=dict(ctrl.baseline)
                assert b==dict(graphs=1,parallel=8,drafts=1)
                active=None
                class Arm:
                    def apply(self,p):
                        nonlocal active
                        a=active=p['build'];ctrl.switch(b if a=='original' else (parent if a=='parent' else candidate),'original' if a=='original' else m[a])
                        for host,role in ctrl.nodes:
                            assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==m[a][role]
                tasks=read('runs/spark-code-014/workloads.json')['validation'] if reference=='wide' else read(r/'workloads.json')['test']
                write_json(out/'protocol.json',dict(reference=reference,baseline=b if reference=='original' else (candidate if reference=='wide' else parent),candidate=candidate,split=split,repeats=5,tasks=tasks))
                def measure(cfg, tasks, policy):
                    sample=measure_grouped(cfg,tasks,policy,ctrl,out)
                    if active=='candidate':
                        host=cfg['hosts'][0]
                        markers=ssh(host,"docker logs dsv41-1017-exl3-tf 2>&1 | grep -F 'rsi per-stream cap' | tail -16")
                        with (out/'feedback.jsonl').open('a') as f:
                            f.write(json.dumps({'cap_events':markers.splitlines()})+'\n')
                    return sample
                compare_engines(Arm(),cfg,tasks,{'build':reference},{'build':'candidate'},out,5,measure=measure)
    finally:restore(out)
if __name__=='__main__':
    audit('wide')
    obs=subprocess.Popen([sys.executable,str(r/'observe.py')])
    try:
        command('-m','spark_rsi.engine_code','compare','--profile','runs/spark-code-012/profile.json','--candidate-profile',r/'profile.json','--builds',r/'build/builds.json','--parent-builds','runs/spark-code-008/build/builds.json','--tasks',r/'workloads.json','--repeats','5','--out',r/'api')
    finally:
        restore(r/'api')
        obs.terminate();obs.wait()
    d=read(r/'api/decision.json')
    if 'mean_gain' not in d.get('train',{}):
        sys.exit('No valid training comparison. Inspect the quality or runtime failure.')
    assert set(read(r/'dispatch.json'))=={'head','worker'}
    if not (r/'api/test/decision.json').exists():audit('parent')
    audit('original')
