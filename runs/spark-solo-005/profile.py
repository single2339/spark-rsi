import hashlib,json,subprocess,sys,tempfile
from pathlib import Path
from spark_rsi.engine_code import phase_profile,pair_lock,ssh
from spark_rsi import bench
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
cfg['engine_client_policy']['max_inflight']=1
imgs=read('runs/spark-solo-004/release/images.json')
prof=read('domains/spark/patches/solo-neural-depth-three/profile.json')
digest=read(r/'trace/trace-build.json')['sha256']
out=r/'phases'
if len(sys.argv)>1:
    arm=r/sys.argv[1]
    digest=read(arm/'build/builds.json')['candidate']['worker']
    out=arm/'phases'
artifact=f'.local/state/spark-rsi/builds/{digest}/tf-dsv41-lanes'
src,dst=imgs['worker']['host'],imgs['head']['host']
samples=read(r/'solo-004/screen/result.json')['rows']
tasks=[dict(id=x['id'],prompt=p,max_tokens=768) for x,p in zip(samples,read(r/'protocol.json')['train'][:3])]
with pair_lock(), tempfile.TemporaryFile() as f:
    subprocess.run(['ssh',src,'cat '+artifact],stdout=f,check=True)
    f.seek(0);assert hashlib.sha256(f.read()).hexdigest()==digest;f.seek(0)
    command=f'umask 077; mkdir -p {Path(artifact).parent} && t=$(mktemp) && cat > "$t" && test $(sha256sum "$t" | cut -d" " -f1) = {digest} && chmod 555 "$t" && mv "$t" {artifact}'
    subprocess.run(['ssh',dst,command],stdin=f,check=True)
    phase_profile(cfg,tasks,prof,out,digest,expert_markers=True)
    health=bench.preflight(cfg)
    hashes={k:ssh(v['host'],'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0] for k,v in imgs.items()}
    assert hashes=={k:v['binary'] for k,v in imgs.items()}
    write_json(out/'health-after.json',dict(hashes=hashes,status=health))
