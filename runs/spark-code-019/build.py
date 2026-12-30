"""Build and stage the trace-only lane binary from the deployed source copy."""
import hashlib
import json
import subprocess
import uuid
from pathlib import Path
from spark_rsi.engine_code import ssh, pair_lock

run = Path(__file__).parent
cfg = json.loads(Path('domains/spark/engine-config.json').read_text())
builder = cfg['hosts'][1]
work = '.local/state/spark-rsi/expert-replay-' + uuid.uuid4().hex
image = json.loads((Path('runs/spark-code-003/build/recipe.json')).read_text())['image']
source = 'deepseek-1017-data/root-cause/src'

with pair_lock():
    for name in ('prompt.zig','round.zig','exl3_experts.zig','tri_norm.zig','lanes.zig','lanes_main.zig','model.zig'):
        file='zig/src/families/dsv41/'+name
        assert ssh(builder, f'sha256sum {source}/{file}').split()[0] == hashlib.sha256((Path('runs/spark-code-001/upstream')/file).read_bytes()).hexdigest()
    ssh(builder, f'umask 077; mkdir {work} && cp -r --reflink=auto {source} {work}/src')
    def cmd(host,command,**opts):
        return subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',host,command],check=True,**opts)
    cmd(builder,f'cd {work}/src && git apply -',input=(run/'trace.patch').read_bytes())
    dest=work+'/src/zig/src/families/dsv41/read.cubin'
    cmd(builder,f'cat > {work}/read.cu && /usr/local/cuda/bin/nvcc -O3 -arch=sm_121 --cubin {work}/read.cu -o {dest}',input=(run/'gate.cu').read_bytes())
    build = (f'docker run --rm --network none --cpus 3 --memory 4g -v "$HOME/{work}:/work" '
             f'--entrypoint /bin/sh {image} -c "cd /work/src && /opt/zig/zig build '
             '-Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast '
             '--prefix /work/out -j2 serving-rank"')
    with (run/'trace-build.log').open('wb') as log:
        cmd(builder,build,stdout=log,stderr=subprocess.STDOUT)
    binary=cmd(builder,f'cat {work}/out/bin/tf-dsv41-lanes',capture_output=True).stdout
    digest=hashlib.sha256(binary).hexdigest()
    for host in cfg['hosts']:
        dest=f'.local/state/spark-rsi/builds/{digest}'
        put=f'set -eu; umask 077; mkdir -p {dest}; tmp=$(mktemp {dest}/.install.XXXXXXXX); '
        put+=f'trap \'rm -f "$tmp"\' EXIT; cat > "$tmp"; test "$(sha256sum < "$tmp" | cut -d" " -f1)" = {digest}; '
        put+=f'chmod 0555 "$tmp"; mv "$tmp" {dest}/tf-dsv41-lanes'
        cmd(host,put,input=binary)
    (run/'trace-build.json').write_text(json.dumps(dict(work=work,image=image,sha256=digest),indent=2)+'\n')
