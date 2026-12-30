"""Paired native endpoint audit. All three builds are named by content hashes."""
from pathlib import Path
import json,subprocess,sys
from spark_rsi.engine_code import CodeController, measure_grouped, pair_lock, ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def command(*args):subprocess.run([sys.executable,*map(str,args)],check=True)
def restore(out):
    if (out/'engine-transaction.json').exists():command('runs/spark-code-009/verify_restore.py','../spark-code-018/'+out.name)
def audit(reference):
    cfg=read('domains/spark/engine-config.json')
    candidate=read(r/'profile.json');m=read(r/'build/builds.json')
    m['parent']=read('runs/spark-code-008/build/builds.json')['candidate']
    parent=read('runs/spark-code-012/profile.json')
    m['fixed16']=read('runs/spark-code-013/build/builds.json')['candidate']
    split='train' if reference=='fixed16' else 'test'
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
                tasks=read(r/'workloads.json')[split]
                write_json(out/'protocol.json',dict(reference=reference,baseline=b if reference=='original' else parent,candidate=candidate,split=split,repeats=5,tasks=tasks))
                def measure(cfg, tasks, policy):
                    sample=measure_grouped(cfg,tasks,policy,ctrl,out)
                    if active=='candidate':
                        evidence={}
                        for host,role in ctrl.nodes:
                            tag=ssh(host,"docker logs dsv41-1017-exl3-tf 2>&1 | grep -m1 -F 'dsv41 compact gate variant='")
                            assert tag.strip(),role
                            evidence[role]=dict(dispatch=tag.strip(),process_sha256=m[active][role])
                        write_json(out/'candidate-dispatch.json',evidence)
                    return sample
                compare_engines(Arm(),cfg,tasks,{'build':reference},{'build':'candidate'},out,5,measure=measure)
    finally:restore(out)
if __name__=='__main__':
    audit('fixed16')
    try:
        command('-m','spark_rsi.engine_code','compare','--profile','runs/spark-code-012/profile.json','--candidate-profile',r/'profile.json','--builds',r/'build/builds.json','--parent-builds','runs/spark-code-008/build/builds.json','--tasks',r/'workloads.json','--repeats','5','--out',r/'api')
    finally:
        restore(r/'api')
    d=read(r/'api/decision.json')
    if 'mean_gain' not in d.get('train',{}):
        sys.exit('No valid training comparison. Inspect the quality or runtime failure.')
    if not (r/'api/test/decision.json').exists():audit('parent')
    audit('original')
