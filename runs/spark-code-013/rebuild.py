"""Incrementally add pre-run poisoning to the isolated diagnostic, then stage it."""
from pathlib import Path
import json,hashlib,subprocess
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
b=json.loads((r/'trace-build.json').read_text())
work=b['work'];builder=cfg['hosts'][1];im=b['image']
def cmd(host,command,**kw):
    return subprocess.run(['/usr/bin/ssh','-oBatchMode=yes',host,command],check=True,**kw)
def update():
    path='zig/src/families/dsv41/exl3_experts.zig'
    old=(r/'replay.zig').read_bytes(); needle=b'        try a.record(s);'
    new=old.replace(needle,b'        try s.d.check(s.d.api.cuMemsetD32Async(sc.z, 0x7fc00001, count, s.handle), "poison gate output");\n'+needle)
    assert old!=new and old.count(needle)==1
    src=cmd(builder,f'cat {work}/src/{path}',capture_output=True).stdout
    assert src.count(old)==1
    cmd(builder,f'cat > {work}/src/{path}',input=src.replace(old,new))
    (r/'trace-v1.patch').write_bytes((r/'trace.patch').read_bytes())
    (r/'replay.zig').write_bytes(new)
    subprocess.run([__import__('sys').executable,str(r/'prepare.py')],check=True)
    build=f'docker run --rm --network none --cpus 3 --memory 4g -v "$HOME/{work}:/work" --entrypoint /bin/sh {im} -c "cd /work/src && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast --prefix /work/out -j2 serving-rank"'
    with (r/'trace-final.log').open('wb') as f:cmd(builder,build,stdout=f,stderr=subprocess.STDOUT)
    binary=cmd(builder,f'cat {work}/out/bin/tf-dsv41-lanes',capture_output=True).stdout
    digest=hashlib.sha256(binary).hexdigest()
    for host in cfg['hosts']:
        dest='.local/state/spark-rsi/builds/'+digest
        cmd(host,f'set -eu; umask 077; mkdir -p {dest}; tmp=$(mktemp {dest}/.install.XXXXXXXX); cat > "$tmp"; test "$(sha256sum < "$tmp" | cut -d" " -f1)" = {digest}; chmod 0555 "$tmp"; mv "$tmp" {dest}/tf-dsv41-lanes',input=binary)
    write_json(r/'trace-final.json',{**b,'sha256':digest,'patch_sha256':hashlib.sha256((r/'trace.patch').read_bytes()).hexdigest(),'cuda_sha256':hashlib.sha256((r/'gate.cu').read_bytes()).hexdigest()})
with pair_lock():update()
