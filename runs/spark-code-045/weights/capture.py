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
qs=read(r/'independent-input.json')
req=[dict(name=f'g{rep}-q{j}',prompt=q['prompt']+q['oracle'][:-1],max_tokens=1) for rep in range(2) for j,q in enumerate(qs)]
out=r/'capture'
replay(out,read('runs/spark-code-044/pipeline/trace-build.json')['sha256'],req)
h,w=[events(out,role) for role in ('head','worker')]
for key in ('pipeline_group','joint_group','joint_layer'):assert [x for x in h if key in x]==[x for x in w if key in x]
for g in range(2):
    for j,q in enumerate(qs):
        p,=[v for v in h if v.get('joint_group')==g and v['stream']==j]
        assert [x[0] for x in struct.iter_unpack('<I',base64.b64decode(p['tokens']))]==q['oracle']
records=[v for v in h if 'pipeline_group' in v]
assert {(v['layer'],v['request']) for v in records}=={(i,j) for i in range(40) for j in range(4)} and len(records)==160
layers=[]
for li in range(40):
    row=0;prompt=0
    for v in records:
        if v['layer']==li:
            row|=int.from_bytes(base64.b64decode(v['all']),'little')
            prompt|=int.from_bytes(base64.b64decode(v['prompt']),'little')
    layers.append(dict(layer=li,experts=[i for i in range(385) if row>>i&1],prompt_experts=[i for i in range(385) if prompt>>i&1]))
write_json(r/'masks.json',layers)
