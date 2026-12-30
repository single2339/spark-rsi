"""Audit true full-vocabulary error and greedy margins on real TP2 sparse forwards."""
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
schedule=read(r/'schedule.json')
train=read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]
transfer=read('runs/spark-code-034/independent-input.json')
prior=read('runs/spark-code-042/live/independent-input.json')
bad=read('runs/spark-code-042/incremental/generated.json')['provisional'][0]
cases=[('train',train,None),('history034',transfer,None),('history042',prior,None),('wrong034',transfer,bad)]
results={}
for name,jobs,wrong in cases:
    out=r/name
    req=[]
    for g,arm in enumerate(schedule):
        for j,q in enumerate(jobs):
            tail=(wrong[j] if wrong else q['oracle'])[:-1]
            req.append(dict(name=f'g{g}-q{j}',prompt=q['prompt']+tail,max_tokens=1))
    replay(out,read(r/'trace-build.json')['sha256'],req)
    hs,ws=[events(out,role) for role in ('head','worker')]
    margins=[x for x in hs if 'margin_group' in x]
    assert margins==[x for x in ws if 'margin_group' in x]
    def predictions(rows):
        return {(v['joint_group'],v['stream']):[z[0] for z in struct.iter_unpack('<I',base64.b64decode(v['tokens'],validate=True))] for v in rows if 'joint_group' in v}
    pred=predictions(hs);assert pred==predictions(ws)
    times=[{v['joint_timing']:v['full_ns']/1e6 for v in rows if 'joint_timing' in v} for rows in (hs,ws)]
    for j,q in enumerate(jobs):
        need=len(q['oracle'])
        if wrong:need=next((i+1 for i,(a,b) in enumerate(zip(q['oracle'],wrong[j])) if a!=b),min(need,len(wrong[j])))
        assert pred[0,j][:need]==q['oracle'][:need]
    scores={}
    for idx in range(1,6):
        arm=schedule[idx];data=[v for v in margins if v['margin_group']==idx]
        assert len({(v['request'],v['position']) for v in data})==sum(len(pred[0,j]) for j in range(4))==len(data)
        for v in data:
            key=v['request'];pos=v['position']
            assert v['reference']==pred[0,key][pos] and v['candidate']==pred[idx,key][pos]
            assert not v['strict'] or v['candidate']==v['reference']
        sample=[]
        for i in range(6,len(schedule)):
            if schedule[i]!=arm:continue
            sample.append(max(t[i] for t in times))
            assert all(pred[i,j]==pred[idx,j] for j in range(4))
        assert len(sample)==3
        scores[str(arm)]=dict(n=len(data),equal=sum(v['reference']==v['candidate'] for v in data),
             strict=sum(v['strict'] for v in data),whole_streams=sum(all(v['strict'] for v in data if v['request']==j) for j in range(4)),
             median_ms=median(sample),samples_ms=sample)
    results[name]=scores
    write_json(out/'rows.json',margins)
    write_json(out/'summary.json',scores)
write_json(r/'result.json',dict(cases=results,arms={'0':'six experts','1':'four, original weights','3':'two, renormalized','4':'shared alone','5':'six experts with L2 hints'},
 scope='Greedy diagnostic on teacher-forced or explicitly wrong prefixes. Oracle span is max(target-draft)-min(target-draft) across all 129280 logits. A gap exceeding this span is sufficient. Calculating it requires the actual target, so it is not an online acceptance rule. Three rotated timing runs per arm exclude all logit audit readback.'))
