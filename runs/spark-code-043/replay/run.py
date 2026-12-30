"""Measure the cost of local experts and cross-rank gathers on a frozen, exact target forward."""
import base64,json,os,sys,subprocess,struct
from pathlib import Path
from statistics import median
from concurrent.futures import ThreadPoolExecutor
from spark_rsi.engine_code import CodeController,ssh,pair_lock
from spark_rsi.bench import preflight
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('runs/spark-code-032/wide/train-protocol.json')['profile']

def replay(out,binary,requests):
    if (out/'final-health.json').exists():return
    out.mkdir()
    try:
        with pair_lock(),CodeController(cfg,out) as ctrl:
            preflight(cfg)
            ctrl.phase,ctrl.current='changing',None;ctrl.journal()
            for h,role in ctrl.nodes:ctrl.remote(h,role,'stop')
            for h,role in ctrl.nodes:ctrl.remote(h,role,'prepare',phase_profile=True,requests=requests,profile=profile,inflight=4,binary=binary,native_timing=True)
            for h,role in reversed(ctrl.nodes):ctrl.remote(h,role,'start')
            def collect(node):
                h,role=node
                rc=ssh(h,'docker wait dsv41-1017-exl3-tf',timeout=300).strip()
                log=ssh(h,'docker logs dsv41-1017-exl3-tf 2>&1');(out/(role+'.log')).write_text(log)
                assert rc=='0',(role,log[-1100:])
            with ThreadPoolExecutor(2) as pool:list(pool.map(collect,ctrl.nodes))
    finally:
        if (out/'engine-transaction.json').exists():subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
def events(out,role):return [json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
waves=[('train',read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]),
       ('retired042',read('runs/spark-code-042/live/independent-input.json'))]
schedule=[0,1,2,3,4,1,2,4,3,2,3,1,4,3,4,2,1,4,1,3,2]
labels={1:'normal',2:'replay_experts',3:'replay_gathers',4:'replay_both'}
budgets={'train':read('runs/spark-code-040/prefix/frontier.json')['cases']['train']['budget_ms'],
         'retired042':4000/read('runs/spark-code-042/service/result.json')['fivefold_rps']}
results={}
for name,jobs in waves:
    requests=[]
    for arm in schedule:
        group=len(requests)//4
        for j,q in enumerate(jobs):
            requests.append(dict(name=f'g{group}-q{j}',prompt=q['prompt']+q['oracle'][:-1],max_tokens=1))
    out=r/name
    replay(out,read(r/'trace-build.json')['sha256'],requests)
    head,worker=[events(out,role) for role in ('head','worker')]
    for key in ('joint_group','logits_group','final_rows'):
        assert [v for v in head if key in v]==[v for v in worker if key in v],key
    times=[{v['joint_timing']:v['full_ns']/1e6 for v in rank if 'joint_timing' in v} for rank in (head,worker)]
    prediction={(v['joint_group'],v['stream']):[t[0] for t in struct.iter_unpack('<I',base64.b64decode(v['tokens'],validate=True))] for v in head if 'joint_group' in v}
    def scores(group):
        return {(v['request'],v['offset']):(v['bytes'],v['sha256']) for v in head if v.get('logits_group')==group}
    start=0
    control=scores(start)
    positions=sum(len(q['oracle']) for q in jobs)
    assert sum(n for n,_ in control.values())==positions*129280*4
    for k in range(1,5):assert scores(start+k)==control,(name,labels[k])
    ms={v:[] for v in labels.values()}
    for k,arm in enumerate(schedule):
        group=start+k
        for j,q in enumerate(jobs):assert prediction[group,j]==q['oracle'],(name,k,j)
        if k>=5:ms[labels[arm]].append(max(t[group] for t in times))
    assert all(len(v)==4 for v in ms.values())
    results[name]=dict(positions=positions,bytes_validated_per_arm=positions*129280*4,
                       median_ms={k:median(v) for k,v in ms.items()},samples_ms=ms,
                       four_request_fivefold_budget_ms=budgets[name])
write_json(r/'result.json',dict(cases=results,exact=True,scope='Same input and retained KV operations, four timed runs per arm after full-vocabulary checks on both ranks. Capture-mode device tensors replace expert projection and/or output gathers. Diagnostic timings only; captured values cannot serve new requests.'))
