from concurrent.futures import ThreadPoolExecutor
import json,sys
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock,phase_profile,CodeController,ssh
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
arm=sys.argv[1];dest=r/arm/'diagnostic'
binary=read(dest/'trace-build.json')['sha256']
cfg=read('domains/spark/engine-config.json');cfg['engine_client_policy']['max_inflight']=1
prof=read('domains/spark/patches/solo-expert-prefetch-first/profile.json')
refs=read(r/'solo-004/screen/result.json')['rows'][:3]
jobs=read(r/'phases/protocol.json')['requests']
tasks=[dict(id=str(i),prompt=p,max_tokens=768) for i,p in enumerate(read(r/'protocol.json')['train'][:3])]
imgs=read('runs/spark-solo-004/release/images.json')
def restored(out):
    hashes={key:ssh(img['host'],'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0] for key,img in imgs.items()}
    assert hashes=={key:img['binary'] for key,img in imgs.items()}
    write_json(out/'restored.json',dict(hashes=hashes,health=bench.preflight(cfg)))
def check_answers(entries):
    req=[x for x in entries if 'token_sha' in x]
    assert len(req)==len(refs)
    for x,y in zip(req,refs,strict=True):
        assert x['token_sha']==y['engine']['token_sha'] and x['tokens']==y['usage']['completion_tokens'] and x['reason']=='stop'
out=dest/'audit'
if not (out/'summary.json').exists():
    out.mkdir(exist_ok=False)
    for j,ref in zip(jobs,refs,strict=True):j['expect_sha']=ref['engine']['token_sha']
    with pair_lock(),CodeController(cfg,out) as ctrl:
        assert ctrl.baseline==prof;bench.preflight(cfg)
        ctrl.phase,ctrl.current='changing',None;ctrl.journal()
        for h,k in ctrl.nodes:ctrl.remote(h,k,'stop')
        for h,k in ctrl.nodes:ctrl.remote(h,k,'prepare',phase_profile=True,native_timing=True,requests=jobs,profile=prof,inflight=1,binary=binary)
        for h,k in reversed(ctrl.nodes):ctrl.remote(h,k,'start')
        def collect(node):
            h,k=node;status=ssh(h,'docker wait dsv41-1017-exl3-tf',timeout=180).strip()
            log=ssh(h,'docker logs dsv41-1017-exl3-tf 2>&1')
            (out/(k+'.log')).write_text(log);assert status=='0'
            rows=[json.loads(s) for s in log.splitlines() if s.startswith('{')]
            if k=='head':check_answers(rows)
            data=[x for x in rows if x.get('gate_audit')]
            shapes={}
            for x in data:
                item=shapes.setdefault(x['rows'],dict(layers=[],checked=0,different=0))
                item['layers'].append(x['layer'])
                for n in ['checked','different']:item[n]+=x[n]
            return k,shapes
        with ThreadPoolExecutor(2) as pool:summary=dict(pool.map(collect,ctrl.nodes))
    restored(out);write_json(out/'summary.json',summary)
out=dest/'timings'
if not (out/'profile.json').exists():
    with pair_lock():phase_profile(cfg,tasks,prof,out,binary,expert_markers=True)
    restored(out)
profile=read(out/'profile.json');check_answers(profile['head'])
summary=read(dest/'audit/summary.json')
for k,shapes in summary.items():
 assert set(shapes)=={'1','2','3','4'} and all(len(set(v['layers']))==40 and v['checked']>0 and v['different']==0 for v in shapes.values()),(k,shapes)
print('Kernel output and profile verified',arm,flush=True)
if len(sys.argv)==2:
    import subprocess
    # Reuse the same three prompts and GPU timestamps for the losing builds too.
    for other in read(r/'selection.json')['training']:
        if other==arm:continue
        if not (r/other/'diagnostic/trace-build.json').exists():
            subprocess.run([sys.executable,'-u',str(r/'diagnostic.py'),other],check=True)
        subprocess.run([sys.executable,'-u',str(r/'check_kernel.py'),other,'single'],check=True)
