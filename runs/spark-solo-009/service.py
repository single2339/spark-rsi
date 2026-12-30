import json, sys, time
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock,CodeController,ssh
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json');cfg['timeout_s']=120
prof=read('domains/spark/patches/solo-draft-acceptance/profile.json')
imgs=read('runs/spark-solo-006/release/images.json')
orig={k:v['binary'] for k,v in imgs.items()}
protocol=read(r/(sys.argv[3] if len(sys.argv)>3 else 'protocol.json'))
action,arm=sys.argv[1:3]
if action=='confirm' and not (r/'measured-3.json').exists():
    raise SystemExit('Independent samples are sealed until the third training measurement has been recorded.')
if action=='confirm' and not (r/'solo-006/baseline-recheck/health-after.json').exists():
    import subprocess
    subprocess.run([sys.executable,'-u',str(Path(__file__)),'baseline-recheck','solo-006'],check=True)
split='train' if action in ('screen','baseline-recheck') else 'independent'
prompts=protocol[split]
root=(r/arm/action);root.mkdir(parents=True,exist_ok=False)
b=None if arm=='solo-006' else read(r/arm/'build/builds.json')
if b: assert b['original']==orig
rows=[]
def request(i,p):
    q=dict(id=str(i),prompt=p,expected='',check='exact',max_tokens=768)
    x=bench.request_task(cfg,q,time.monotonic())
    if 'error' in x or x.get('finish_reason')!='stop' or not x['engine']['token_sha'] or x['usage']['completion_tokens']<50 or x['usage']['prompt_tokens_details']['cached_tokens']!=0:
        write_json(root/'failure.json',x)
        for h,k in ctrl.nodes:
            (root/(k+'-failure.log')).write_text(ssh(h,'docker logs --tail 100 dsv41-1017-exl3-tf 2>&1'))
        raise ValueError(str(x)[:750])
    x.pop('ok')
    return x
def signature(x):return (x['text'],x['usage'],x['finish_reason'],x['engine']['token_sha'])
def summary(xs):
    n=sum(x['usage']['completion_tokens'] for x in xs)
    return dict(tps=(n-len(xs))/sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in xs),e2e=n/sum(x['e2e_s'] for x in xs),mean_ttft_s=sum(x['ttft_s'] for x in xs)/len(xs),tokens=n)
bench.preflight(cfg)
refs={}
if arm!='solo-006' and action=='screen':
    ref=read(r/'solo-006/screen/result.json')['rows']
    refs={x['id']:signature(x) for x in ref}
with pair_lock(),CodeController(cfg,root) as ctrl:
    assert ctrl.baseline==prof
    order=(['A','B','B','A'] if action in ('confirm','historical','kernel-confirm','kernel-repeat') else ['A' if arm=='solo-006' else 'B']*2)
    prev=None
    for rep,label in enumerate(order):
        if prev!=label:
            if b:ctrl.switch(prof,b['candidate'] if label=='B' else 'original')
            for h,k in ctrl.nodes:
                digest=ssh(h,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]
                assert digest==(b['candidate'] if label=='B' else orig)[k]
            request(0,protocol['warmup'])
        prev=label
        group=[]
        for i,p in enumerate(prompts):
            x=request(i,p);x.update(arm=label,rep=rep)
            sig=signature(x)
            x['match']=refs.setdefault(x['id'],sig)==sig
            group.append(x);rows.append(x)
        write_json(root/'samples.json',rows)
        print(rep,label,summary(group),all(x['match'] for x in group),flush=True)
        if label=='B' and rep==order.index(label):
            flags={k:[line for line in ssh(h,'docker logs dsv41-1017-exl3-tf 2>&1').splitlines() if 'rsi solo '+arm in line] for h,k in ctrl.nodes}
            write_json(root/'execution.json',flags)
            assert flags['head'],flags
result=dict(rows=rows,scores={a:summary([x for x in rows if x['arm']==a]) for a in set(order)},match=all(x['match'] for x in rows))
if action in ('confirm','historical','kernel-confirm','kernel-repeat'):
    result['pairs']=[summary([x for x in rows if x['rep']==i])['tps']/summary([x for x in rows if x['rep']==j])['tps'] for i,j in ((1,0),(2,3))]
write_json(root/'result.json',result)
state=bench.preflight(cfg)
state['hashes']={k:ssh(h,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0] for h,k in ctrl.nodes}
assert state['hashes']==orig
write_json(root/'health-after.json',state)
