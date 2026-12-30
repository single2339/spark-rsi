import hashlib,json,subprocess,uuid
from pathlib import Path
from spark_rsi.engine_code import ssh
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
host=cfg['hosts'][1]
source='deepseek-1017-data/root-cause/src'
work='group-service-'+uuid.uuid4().hex
remote='.local/state/spark-rsi/'+work
image=json.loads((r/'trace-build.json').read_text())['image']
patch=(r/'service.patch').read_bytes()
paths=[line.split()[2][2:] for line in patch.decode().splitlines() if line.startswith('diff --git ')]
for path in paths:
 assert ssh(host,f'sha256sum {source}/{path}').split()[0]==hashlib.sha256((Path('runs/spark-code-001/upstream')/path).read_bytes()).hexdigest()
(r/'service-recipe.json').write_text(json.dumps(dict(work=work,source=source,image=image,files=paths,sha256=hashlib.sha256(patch).hexdigest()),indent=2)+'\n')
ssh(host,f'umask 077; mkdir {remote} && cp -r --reflink=auto {source} {remote}/src')
def run(command,**args):
 return subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',host,command],check=True,**args)
run(f'cd {remote}/src && git apply -',input=patch)
command=(f'docker run --rm --network none --cpus 3 --memory 4g -v "$HOME/{remote}:/work" --entrypoint /bin/sh {image} '
          '-c "cd /work/src && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast --prefix /work/candidate-out -j2 native serving-rank"')
with (r/'service-build.log').open('wb') as log:
 run(command,stdout=log,stderr=subprocess.STDOUT)
