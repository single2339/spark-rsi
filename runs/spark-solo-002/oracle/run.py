import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import CodeController, pair_lock, ssh
from spark_rsi.evolve import write_json

r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
ref=read('runs/spark-solo-001/train-035.json')['rows'][:3]
prompts=read('runs/spark-solo-001/protocol.json')['train']
def tokenize(data):
    with bench.http_json(cfg['endpoint']+'/tokenize',data) as response:
        return json.load(response)['tokens']
examples=[]
for x,p in zip(ref,prompts,strict=True):
    q=tokenize(dict(model=cfg['model'],messages=[dict(role='user',content=p)],chat_template_kwargs={'thinking':False},add_generation_prompt=True))
    ids=tokenize(dict(prompt=x['text'],add_special_tokens=False))+[1]
    sha=hashlib.sha256(','.join(map(str,ids)).encode()).hexdigest()[:12]
    if sha==x['engine']['token_sha'] and len(q)==x['usage']['prompt_tokens']:
        examples.append(dict(prompt=q,oracle=ids,expect_sha=sha,max_tokens=768))
assert examples
order=[5,3,9,5,5,9,3]
jobs=[dict(**x,name=f'b{b}-q{j}',width=width) for b,width in enumerate(order) for j,x in enumerate(examples)]
write_json(r/'protocol.json',dict(jobs=jobs,order=order,warmup_groups=1,concurrent=1))
binary=read(r/'trace-build.json')['sha256']
prof=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
imgs=read('runs/deploy-035/images.json')
with pair_lock(),CodeController(cfg,r) as ctrl:
    bench.preflight(cfg)
    assert ctrl.baseline==prof
    for h,k in ctrl.nodes:
        assert ssh(h,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==imgs[k]['binary']
    ctrl.phase,ctrl.current='changing',None
    ctrl.journal()
    for h,k in ctrl.nodes: ctrl.remote(h,k,'stop')
    for h,k in ctrl.nodes:
        ctrl.remote(h,k,'prepare',phase_profile=True,native_timing=True,requests=jobs,profile={**prof,'drafts':0},inflight=1,binary=binary)
    for h,k in reversed(ctrl.nodes): ctrl.remote(h,k,'start')
    def collect(node):
        h,k=node
        code=ssh(h,'docker wait dsv41-1017-exl3-tf',timeout=240).strip()
        logs=ssh(h,'docker logs dsv41-1017-exl3-tf 2>&1')
        (r/(k+'.log')).write_text(logs)
        return code
    with ThreadPoolExecutor(2) as pool: status=list(pool.map(collect,ctrl.nodes))
assert status==['0','0'],status
rows=[json.loads(l) for l in (r/'head.log').read_text().splitlines() if l.startswith('{')]
dur={x['name']:x['verify_ns']/1e9 for x in rows if 'verify_ns' in x}
out={}
for job,x in zip(jobs,[x for x in rows if 'reply' in x],strict=True):
    assert job['name']==x['name'] and x['reply']==job['oracle'] and x['equal'] and x['reason']=='stop'
    if job['name'].startswith('b0-'):continue
    y=out.setdefault(job['width'],dict(tokens=0,seconds=0,rounds=0,accepted=0,drafted=0))
    y['tokens']+=x['tokens']-1;y['seconds']+=dur[x['name']]
    for k in ('rounds','accepted','drafted'): y[k]+=x[k]
for y in out.values(): y['tps']=y['tokens']/y['seconds']
write_json(r/'results.json',out)
print(out)
