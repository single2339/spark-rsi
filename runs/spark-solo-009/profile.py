import hashlib,json,subprocess,sys,tempfile
from pathlib import Path
from spark_rsi.engine_code import phase_profile,pair_lock,ssh
from spark_rsi import bench
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
cfg['engine_client_policy']['max_inflight']=1
imgs=read('runs/spark-solo-006/release/images.json')
prof=read('domains/spark/patches/solo-draft-acceptance/profile.json')
name=sys.argv[1]
split=sys.argv[2] if len(sys.argv)>2 else 'train'
arm=r/name
digest=imgs['worker']['binary'] if name=='solo-006' else read(arm/'build/builds.json')['candidate']['worker']
wall='--wall' in sys.argv
out=arm/(('wall-' if wall else 'phases-')+split)
artifact=f'.local/state/spark-rsi/builds/{digest}/tf-dsv41-lanes'
src,dst=imgs['worker']['host'],imgs['head']['host']
tasks=[dict(id=str(i),prompt=t,max_tokens=768) for i,t in enumerate(read(r/'protocol.json')[split])]
with pair_lock(), tempfile.TemporaryFile() as f:
    subprocess.run(['ssh',src,'cat '+artifact],stdout=f,check=True)
    f.seek(0);assert hashlib.sha256(f.read()).hexdigest()==digest;f.seek(0)
    command=f'umask 077; mkdir -p {Path(artifact).parent} && t=$(mktemp) && cat > "$t" && test $(sha256sum "$t" | cut -d" " -f1) = {digest} && chmod 555 "$t" && mv "$t" {artifact}'
    subprocess.run(['ssh',dst,command],stdin=f,check=True)
    phase_profile(cfg,tasks,prof,out,digest,expert_markers=name!='TRACE',round_wall_only=wall)
    health=bench.preflight(cfg)
    hashes={k:ssh(v['host'],'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0] for k,v in imgs.items()}
    assert hashes=={k:v['binary'] for k,v in imgs.items()}
    write_json(out/'health-after.json',dict(hashes=hashes,status=health))
