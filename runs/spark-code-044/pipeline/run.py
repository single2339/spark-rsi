"""Capture actual per-request, per-layer masks from the full joint target verifier."""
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
cases={
    'train':read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4],
    'independent034':read('runs/spark-code-034/independent-input.json'),
    'independent039':read('runs/spark-code-040/independent-input.json'),
}
req=[]
for name,qs in cases.items():
    for rep in range(2):
        for j,q in enumerate(qs):
            req.append(dict(name=f'{name}-{rep}-{j}',prompt=q['prompt']+q['oracle'][:-1],max_tokens=1))
out=r/'capture'
replay(out,read(r/'trace-build.json')['sha256'],req)
h,w=[events(out,role) for role in ('head','worker')]
for key in ('pipeline_group','joint_group','joint_layer'):
    assert [v for v in h if key in v]==[v for v in w if key in v]
pred={(v['joint_group'],v['stream']):[n[0] for n in struct.iter_unpack('<I',base64.b64decode(v['tokens']))] for v in h if 'joint_group' in v}
for i,qs in enumerate(cases.values()):
    assert all(pred[i*2+rep,j]==q['oracle'] for rep in (0,1) for j,q in enumerate(qs))
records=[v for v in h if 'pipeline_group' in v]
assert len(records)==3*40*4
write_json(r/'masks.json',records)
