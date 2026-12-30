import sys
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import CodeController,pair_lock,ssh
from spark_rsi.evolve import write_json

r=Path(__file__).parent/(sys.argv[1] if len(sys.argv)>1 else 'trace')
old=Path('runs/spark-solo-006')
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
images=read(old/'release/images.json')
prof=read('domains/spark/patches/solo-draft-acceptance/profile.json')
jobs=[]
split=sys.argv[2] if len(sys.argv)>2 else 'train'
source=Path(sys.argv[3]) if len(sys.argv)>3 else r.parent/'solo-006/screen/result.json'
rows=[x for x in read(source)['rows'] if x['arm']=='A']
for j,p in enumerate(read(Path(__file__).parent/'protocol.json')[split]):
        body=dict(model=cfg['model'],messages=[dict(role='user',content=p)],chat_template_kwargs={'thinking':False},add_generation_prompt=True)
        with bench.http_json(cfg['endpoint']+'/tokenize',body) as f: ids=json.load(f)['tokens']
        assert len(ids)==rows[j]['usage']['prompt_tokens']
        jobs.append(dict(name=str(j),prompt=ids,max_tokens=768,expect_sha=rows[j]['engine']['token_sha']))
if split=='independent':jobs=[{**job,'name':str(rep)+'-'+job['name']} for rep in range(2) for job in jobs]
write_json(r/'jobs.json',jobs)
binary=read(r/'trace-build.json')['sha256']
with pair_lock(),CodeController(cfg,r) as ctrl:
    bench.preflight(cfg);assert ctrl.baseline==prof
    for h,k in ctrl.nodes:assert ssh(h,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==images[k]['binary']
    ctrl.phase,ctrl.current='changing',None
    ctrl.journal()
    for h,k in ctrl.nodes:ctrl.remote(h,k,'stop')
    for h,k in ctrl.nodes:ctrl.remote(h,k,'prepare',phase_profile=True,native_timing=r.name in ("shadow","target-audit"),requests=jobs,profile=prof,inflight=1,binary=binary)
    for h,k in reversed(ctrl.nodes):ctrl.remote(h,k,'start')
    def collect(node):
        h,k=node
        code=ssh(h,'docker wait dsv41-1017-exl3-tf',timeout=300).strip()
        (r/(k+'.log')).write_text(ssh(h,'docker logs dsv41-1017-exl3-tf 2>&1'))
        return code
    with ThreadPoolExecutor(2) as pool: status=list(pool.map(collect,ctrl.nodes))
assert status==['0','0'],status
write_json(r/'health-after.json',bench.preflight(cfg))
