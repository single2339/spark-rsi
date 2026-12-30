from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import CodeController,pair_lock,ssh
from spark_rsi.evolve import write_json

r=Path(__file__).parent/'trace'
old=Path('runs/spark-solo-002')
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
images=read(old/'release/images.json')
prof=read('domains/spark/patches/solo-short-draft-block/profile.json')
jobs=[]
for label,file,split,run in [('a','protocol','train','screen'),('b','historical-protocol','independent','historical'),('c','fallback-protocol','independent','confirm')]:
    rows=[x for x in read(old/'SMALL_PADDED'/run/'result.json')['rows'] if x['arm']=='B'][:3]
    for j,p in enumerate(read(old/(file+'.json'))[split]):
        body=dict(model=cfg['model'],messages=[dict(role='user',content=p)],chat_template_kwargs={'thinking':False},add_generation_prompt=True)
        with bench.http_json(cfg['endpoint']+'/tokenize',body) as f: ids=json.load(f)['tokens']
        assert len(ids)==rows[j]['usage']['prompt_tokens']
        jobs.append(dict(name=label+str(j),prompt=ids,max_tokens=768,expect_sha=rows[j]['engine']['token_sha']))
write_json(r/'jobs.json',jobs)
binary=read(r/'trace-build.json')['sha256']
with pair_lock(),CodeController(cfg,r) as ctrl:
    bench.preflight(cfg);assert ctrl.baseline==prof
    for h,k in ctrl.nodes:assert ssh(h,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==images[k]['binary']
    ctrl.phase,ctrl.current='changing',None
    ctrl.journal()
    for h,k in ctrl.nodes:ctrl.remote(h,k,'stop')
    for h,k in ctrl.nodes:ctrl.remote(h,k,'prepare',phase_profile=True,native_timing=True,requests=jobs,profile=prof,inflight=1,binary=binary)
    for h,k in reversed(ctrl.nodes):ctrl.remote(h,k,'start')
    def collect(node):
        h,k=node
        code=ssh(h,'docker wait dsv41-1017-exl3-tf',timeout=300).strip()
        (r/(k+'.log')).write_text(ssh(h,'docker logs dsv41-1017-exl3-tf 2>&1'))
        return code
    with ThreadPoolExecutor(2) as pool: status=list(pool.map(collect,ctrl.nodes))
assert status==['0','0'],status
write_json(r/'health-after.json',bench.preflight(cfg))
