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
        digest=code.ssh(host,"docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe").split()[0]
        assert digest in (manifest['parent'][role],manifest['candidate'][role],manifest['original'][role])
        events[role]=digest
    with (out/'executables.jsonl').open('a') as f: f.write(json.dumps(dict(tasks=[t['id'] for t in tasks],ranks=events))+'\n')
    return result
code.measure_grouped=tracked
def verify(out):
    if (out/'engine-transaction.json').exists():
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-029/'+out.name],check=True)
if not (r/"api/decision.json").exists():
    with code.pair_lock():
        preflight(cfg)
        for split in ('validation','test'):
            path=r/('original-quality-'+split+'.json')
            if path.exists():
                records=read(path)
            else:
                with ThreadPoolExecutor(4) as pool: records=list(pool.map(lambda t:request_task(cfg,t,time.monotonic()),tasks[split]))
                write_json(path,records)
            assert [x['id'] for x in records]==[t['id'] for t in tasks[split]]
        failures=[x['id'] for split in ('validation','test') for x in read(r/('original-quality-'+split+'.json')) if not x['ok']]
        write_json(r/'prequalification.json',dict(eligible=not failures,failed_original=failures,action='Keep all frozen questions in timed comparisons; failure blocks promotion.'))
        code.compare_builds(cfg,tasks,profile,manifest,r/"api",4)
else:
    assert read(r/"api/decision.json")["status"]=="restored"
    assert read(r/"api/protocol.json")["tasks"]==tasks and read(r/"api/build-manifest.json")["candidate"]==manifest["candidate"]
verify(r/"api")
out=r/'original-audit-diagnostic';out.mkdir()
try:
    with code.pair_lock():
        with code.CodeController(cfg,out) as ctrl:
            class Arm:
                def apply(self,settings):
                    label=settings['build']
                    ctrl.switch({k:v for k,v in settings.items() if k!='build'},'original' if label=='original' else manifest[label])
                    assert all(code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==manifest[label][role] for host,role in ctrl.nodes)
            write_json(out/'protocol.json',dict(version='029',eligible=False,audit_only=True,original=ctrl.baseline,candidate=profile,tasks=tasks['test'],repeats=4))
            compare_engines(Arm(),cfg,tasks['test'],{**ctrl.baseline,'build':'original'},{**profile,'build':'candidate'},out,4,measure=partial(original_measure,controller=ctrl,out=out,audit_only=True))
finally:
    verify(out)
