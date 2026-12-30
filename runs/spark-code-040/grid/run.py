"""AB/BA paired native runs in one model load. Restore and verify the deployed service on every exit."""
import json,os,subprocess,sys,statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.bench import preflight
from spark_rsi.engine_code import CodeController,pair_lock,ssh
from spark_rsi.evolve import write_json
root=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
modes=[0,1,0,1,1,0,1,0,0,1]
inputs={'train':read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4],
        'retired034':read('runs/spark-code-034/independent-input.json'),
        'retired039':read(root.parent/'independent-input.json')}
jobs=[];gold={}
for qs in inputs.values():
    for arm in modes:
        b=len(jobs)//4
        for j,q in enumerate(qs):
            name=f'g{b}-q{j}';jobs.append(dict(name=name,prompt=q['prompt'],max_tokens=q['max_tokens']));gold[name]=q['oracle']
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
write_json(root/'protocol.json',dict(arms=modes,cases=list(inputs),warmup=2,requests=jobs,profile=profile,
    rule='All responses and both ranks must agree. Four paired native benefits must average positive on training and each retired transfer set to warrant a new service experiment.'))
digest=read(root/'trace-build.json')['sha256']
out=root/'capture'
if not (out/'final-health.json').exists():
    out.mkdir(exist_ok=True)
    try:
        with pair_lock(),CodeController(cfg,out) as ctrl:
            preflight(cfg)
            ctrl.phase,ctrl.current='changing',None;ctrl.journal()
            for h,role in ctrl.nodes:ctrl.remote(h,role,'stop')
            for h,role in ctrl.nodes:ctrl.remote(h,role,'prepare',phase_profile=True,requests=jobs,profile=profile,inflight=4,binary=digest,native_timing=True)
            for h,role in reversed(ctrl.nodes):ctrl.remote(h,role,'start')
            def collect(node):
                host,role=node
                rc=ssh(host,'docker wait dsv41-1017-exl3-tf',timeout=400).strip()
                log=ssh(host,'docker logs dsv41-1017-exl3-tf 2>&1')
                (out/(role+'.log')).write_text(log);assert rc=='0',(role,log[-400:])
            with ThreadPoolExecutor(2) as pool:list(pool.map(collect,ctrl.nodes))
    finally:
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
def events(role,key):
    return [json.loads(l[l.index('{'):]) for l in (out/(role+'.log')).read_text().splitlines() if '"'+key+'":' in l]
for role in ('head','worker'):
    groups=events(role,'rsi_grid_group')
    assert [(v['rsi_grid_group'],v['arm']) for v in groups]==list(enumerate(modes*3))
    report=events(role,'rsi_grid_verify')
    assert report and all(v['places']>0 for v in report)
    if role=='head':head=report
    else:assert report==head
replies=events('head','reply')
assert len(replies)==len(jobs) and all(v['reason']=='stop' for v in replies) and {v['name']:v['reply'] for v in replies}==gold
batches=events('head','rsi_batch_finished')
assert [v['rsi_batch_finished'] for v in batches]==list(range(1,31))
score={}
for i,key in enumerate(inputs):
    result=[]
    for j in range(2,10,2):
        a,b=i*10+j,i*10+j+1
        if modes[j]:a,b=b,a
        old,new=[batches[x]['elapsed_ms'] for x in (a,b)]
        axes=[[v['places'] for v in head if v['rsi_grid_verify']==g] for g in (a,b)]
        assert len(axes[0])==len(axes[1])>0
        # The 40 layers are identical in shape; target has six routed slots and one shared.
        for a0,a1 in zip(*axes,strict=True):
            assert a0%280==0 and a1==40*(6*(a0//280)+1)
        result.append(dict(parent_ms=old,candidate_ms=new,gain=old/new-1))
    score[key]=dict(pairs=result,mean_gain=statistics.mean(v['gain'] for v in result))
write_json(root/'result.json',dict(scope='Warm paired native engine, identical CLI jobs through EOS, diagnostic instrumentation on both arms.',full_answers=len(gold),
    ranks_match=True,sets=score,advance_to_service=all(x['mean_gain']>0 for x in score.values())))
