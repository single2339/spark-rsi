"""Run standard service gates with a positive log marker from each live candidate process."""
from pathlib import Path
import json,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from spark_rsi import engine_code as code
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json
from spark_rsi.bench import preflight,request_task
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
tasks=read(r/'workloads.json')
profile=read('domains/spark/patches/grouped-gather-adaptive-draft/profile.json')
manifest=read(r/'build/builds.json')
parent=read('runs/spark-code-023/build/builds.json')
manifest.update(parent=parent['candidate'],parent_verify_grouped_prefill=parent['verify_grouped_prefill'])
original_measure=code.measure_grouped
def tracked(cfg,tasks,policy,controller,out):
    result=original_measure(cfg,tasks,policy,controller,out)
    events={}
    for host,role in controller.nodes:
        command="docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe; docker logs dsv41-1017-exl3-tf 2>&1 | grep -m1 -F 'dsv41 routed gate tile=16' || true"
        lines=code.ssh(host,command).splitlines()
        digest=lines[0].split()[0]
        if digest==manifest['candidate'][role]:
            assert len(lines)==2 and lines[1].startswith('dsv41 routed gate tile=16 rows='),(host,lines)
        else:
            assert digest in (manifest['parent'][role],manifest['original'][role]) and len(lines)==1
        events[role]=lines
    with (out/'kernel-dispatch.jsonl').open('a') as f: f.write(json.dumps(dict(tasks=[t['id'] for t in tasks],ranks=events))+'\n')
    return result
code.measure_grouped=tracked
def verify(out):
    if (out/'engine-transaction.json').exists():
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-027/'+out.name],check=True)
if not (r/"api/decision.json").exists():
    with code.pair_lock():
        preflight(cfg)
        for split in ('validation','test'):
            with ThreadPoolExecutor(4) as pool: records=list(pool.map(lambda t:request_task(cfg,t,time.monotonic()),tasks[split]))
            write_json(r/('original-quality-'+split+'.json'),records)
            assert all(x['ok'] for x in records)
        code.compare_builds(cfg,tasks,profile,manifest,r/"api",4)
else:
    assert read(r/"api/decision.json")["status"]=="restored"
    assert read(r/"api/protocol.json")["tasks"]==tasks and read(r/"api/build-manifest.json")["candidate"]==manifest["candidate"]
verify(r/"api")
out=r/'original-audit';out.mkdir()
try:
    with code.pair_lock():
        with code.CodeController(cfg,out) as ctrl:
            class Arm:
                def apply(self,settings):
                    label=settings['build']
                    ctrl.switch({k:v for k,v in settings.items() if k!='build'},'original' if label=='original' else manifest[label])
                    assert all(code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==manifest[label][role] for host,role in ctrl.nodes)
            write_json(out/'protocol.json',dict(version='027',eligible=read(r/'api/decision.json')['recommended']=='candidate',original=ctrl.baseline,candidate=profile,tasks=tasks['test'],repeats=4))
            compare_engines(Arm(),cfg,tasks['test'],{**ctrl.baseline,'build':'original'},{**profile,'build':'candidate'},out,4,measure=partial(tracked,controller=ctrl,out=out))
finally:
    verify(out)
