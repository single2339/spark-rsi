"""Run standard service gates and verify both live process digests."""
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
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
manifest=read(r/'build/builds.json')
parent=read('runs/spark-code-035/build/builds.json')
manifest.update(parent=parent['candidate'],parent_verify_grouped_prefill=parent['verify_grouped_prefill'])
original_measure=code.measure_grouped
def tracked(cfg,tasks,policy,controller,out):
    result=original_measure(cfg,tasks,policy,controller,out)
    events={}
    for host,role in controller.nodes:
        lines=code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').splitlines()
        assert lines[0].split()[0] in {manifest[arm][role] for arm in ('original','parent','candidate')}
        marker='rsi grouped output projections'
        if lines[0].split()[0]==manifest['candidate'][role]:
            seen=code.ssh(host,"docker logs dsv41-1017-exl3-tf 2>&1 | grep -m 1 -F '"+marker+"' || true").strip()
            assert seen in ('',marker),(role,seen)
            lines.append(seen or 'no merge observed for this process')
        events[role]=lines
    with (out/'kernel-dispatch.jsonl').open('a') as f: f.write(json.dumps(dict(tasks=[t['id'] for t in tasks],ranks=events))+'\n')
    if [t['id'] for t in tasks] == [t['id'] for t in read(r/'workloads.json')['regression']]:
        # A previous stable model error remains a token-parity sentinel. Keep its grade and exclude it from timings.
        old=r.with_name('spark-code-029')
        task=next(t for t in read(old/'workloads.json')['test'] if t['id']=='r29-pair')
        ref=next(x for x in read(old/'original-quality-test.json') if x['id']==task['id'])
        x=request_task(cfg,task,time.monotonic());sig=lambda row:(row['finish_reason'],row['text'],row['engine']['token_sha'],row['ok'])
        assert sig(x)==sig(ref)
        write_json(out/('previous-quality-'+events['head'][0].split()[0]+'.json'),x)
    return result
code.measure_grouped=tracked
def verify(out):
    if (out/'engine-transaction.json').exists():
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-036/'+out.name],check=True)
if not (r/"api/decision.json").exists():
    with code.pair_lock():
        preflight(cfg)
        for split in ('validation','test'):
            records=read(r/('original-quality-'+split+'.json'))
            assert [x['id'] for x in records]==[t['id'] for t in tasks[split]] and all(x['ok'] for x in records)
        code.compare_builds(cfg,tasks,profile,manifest,r/"api",4)
else:
    assert read(r/"api/decision.json")["status"]=="restored"
    assert read(r/"api/protocol.json")["tasks"]==tasks and read(r/"api/build-manifest.json")["candidate"]==manifest["candidate"]
verify(r/"api")
out=r/'original-audit'
if (out/'final-health.json').exists() and (out/'decision.json').exists() and 'mean_gain' in read(out/'decision.json'):
    sys.exit(0)
out.mkdir()
try:
    with code.pair_lock():
        with code.CodeController(cfg,out) as ctrl:
            class Arm:
                def apply(self,settings):
                    label=settings['build']
                    ctrl.switch({k:v for k,v in settings.items() if k!='build'},'original' if label=='original' else manifest[label])
                    assert all(code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==manifest[label][role] for host,role in ctrl.nodes)
            write_json(out/'protocol.json',dict(version='036',eligible=read(r/'api/decision.json')['recommended']=='candidate',original=ctrl.baseline,candidate=profile,tasks=tasks['test'],repeats=4))
            compare_engines(Arm(),cfg,tasks['test'],{**ctrl.baseline,'build':'original'},{**profile,'build':'candidate'},out,4,measure=partial(tracked,controller=ctrl,out=out))
finally:
    verify(out)
