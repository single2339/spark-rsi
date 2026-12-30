"""Time native eager incremental generation, then verify independently using the full target."""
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
g34=read('runs/spark-code-034/independent-input.json')
g42=read('runs/spark-code-042/live/independent-input.json')
provisional=read('runs/spark-code-042/incremental/generated.json')['provisional']
modes=[0,1,0,1,0,1,1,0,1,0,1,0]
tr=read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]
cases=[('train',tr,[q['oracle'][:-1] for q in tr]),('transfer034_bad',g34,[v[:-1] for v in provisional[0]]),
       ('transfer042',g42,[v[:-1] for v in provisional[1]]),('prompt042',g42,[[] for _ in g42])]
requests=[]
for case,qs,continuations in cases:
 for mode in modes:
    i=len(requests)//4
    for j,(q,tail) in enumerate(zip(qs,continuations,strict=True)):requests.append(dict(name=f'g{i}-q{j}',prompt=q['prompt']+tail,max_tokens=1))
out=r/'capture'
replay(out,read(r/'trace-build.json')['sha256'],requests)
h,w=map(lambda role:events(out,role),('head','worker'))
def selected(rows,key):return [x for x in rows if key in x]
for key in ['final_rows','logits_group','joint_group']:assert selected(h,key)==selected(w,key),key
digests=selected(h,'logits_group')
def scores(idx):return {(v['request'],v['offset']):(v['bytes'],v['sha256']) for v in digests if v['logits_group']==idx}
pred={(x['joint_group'],x['stream']):[n[0] for n in struct.iter_unpack('<I',base64.b64decode(x['tokens'],validate=True))] for x in selected(h,'joint_group')}
counts={x['final_rows']:x for x in selected(h,'final_rows')}
times=[{v['joint_timing']:v['full_ns']/1e6 for v in selected(rows,'joint_timing')} for rows in (h,w)]
assert len(counts)*4==len(requests)==len(pred)
results={}
for b,(name,qs,tails) in enumerate(cases):
 i0=b*len(modes)
 baseline=scores(i0);candidate=scores(i0+1)
 words=sum(len(tail)+1 for tail in tails)*129280
 assert sum(n for n,_ in baseline.values())==4*words
 same=baseline==candidate
 candidates=[];controls=[];prefix=[]
 for j,(q,tail) in enumerate(zip(qs,tails,strict=True)):
    n=next((k for k,(x,y) in enumerate(zip(tail,q['oracle'])) if x!=y),len(tail))
    # On a wrong-path draft only the predictions through the first mismatch are required to match the original.
    assert pred[i0,j][:n+1]==q['oracle'][:n+1],(name,j,n)
    prefix.append(n)
 for z,mode in enumerate(modes):
    i=i0+z
    assert counts[i]['computed']==(sum(len(x)+1 for x in tails) if mode else counts[i]['old'])
    for j in range(4):assert pred[i,j]==pred[i0,j]
    if z>=2:(candidates if mode else controls).append(max(t[i] for t in times))
 # Pair neighboring arms (ordering alternates); two audit batches are excluded.
 gain=[]
 for j in range(2,len(modes),2):
    a,c=sorted((i0+j,i0+j+1),key=lambda i:modes[i-i0])
    gain.append(max(t[a] for t in times)/max(t[c] for t in times)-1)
 results[name]=dict(reference_rows=counts[i0]['old'],computed_rows=counts[i0+1]['computed'],words_verified=words,
        byte_exact=same,original_ms=controls,candidate_ms=candidates,paired_gains=gain,matching_prefix=prefix)
write_json(r/'result.json',dict(cases=results,all_logits_exact=all(x['byte_exact'] for x in results.values()),scope='Original prompt MMA and down reduction, only final-layer scored rows compacted. Alternating complete joint verification in same process; two audit passes include SHA-256 over every byte of gathered vocabulary scores on both ranks; five timing pairs exclude auditing.'))
assert all(x['byte_exact'] for x in results.values()),'Full vocabulary hash mismatch'
