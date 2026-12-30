import hashlib,io,json,shlex,subprocess,tarfile,uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.bench import preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream/zig/src');family=up/'families/dsv41'
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json');hosts=cfg['hosts']
image=read('runs/spark-code-003/build/recipe.json')['image']
orig=read('runs/spark-code-003/build/builds.json')['original']
def ssh(host,cmd,data=None):
    return subprocess.check_output(['/usr/bin/ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes',host,cmd],input=data)
def pack(files):
    out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w') as tar:
        for name,data in files.items():
            entry=tarfile.TarInfo(name);entry.size=len(data)
            tar.addfile(entry,io.BytesIO(data))
    return out.getvalue()
source=(family/'prompt.zig').read_text()
native=source[source.index('fn aioGather('):source.index('/// The decoder',source.index('fn aioGather('))].replace('fn promptGather(','fn nativeGather(')
main=(r/'replay.zig').read_text()+native+(r/'compact.zig').read_text()
files={n:(family/n).read_bytes() for n in ('config.zig','engram.zig','engram_io.zig','engram_aio.zig')}
files.update({'main.zig':main.encode(),'core.zig':b'pub const direct_io=@import("direct_io.zig");','direct_io.zig':(up/'core/direct_io.zig').read_bytes()})
inputs={s+'.json':json.dumps([q['prompt'] for q in read(r.with_name('spark-code-029')/'trace'/(s+'-protocol.json'))['requests']]).encode() for s in ('train','transfer')}
work='.local/state/spark-rsi/engram-check-'+uuid.uuid4().hex
with pair_lock():
    preflight(cfg)
    host=hosts[1];ssh(host,f'umask 077; mkdir {work} && tar -xf - -C {work}',pack(files))
    cmd=(f'docker run --rm --network none --cpus 3 --memory 3g --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$HOME/{work}:/work" '
         f'--entrypoint /bin/sh {image} -c "cd /work && /opt/zig/zig build-exe --cache-dir /tmp/local --global-cache-dir /tmp/global '
         '-O ReleaseFast -target aarch64-linux-musl -lc --dep core -Mroot=main.zig -Mcore=core.zig -femit-bin=/work/probe"')
    ssh(host,cmd);binary=ssh(host,f'cat {work}/probe')
    digest=hashlib.sha256(binary).hexdigest()
    def run(item):
        rank,host=item;role=('head','worker')[rank]
        def identity():
            assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').decode().split()[0]==orig[role]
        identity()
        ssh(host,f'umask 077; mkdir -p {work} && tar -xf - -C {work}',pack(inputs if rank==1 else {**inputs,'probe':binary}))
        ssh(host,f'chmod 0500 {work}/probe')
        assert ssh(host,f'sha256sum {work}/probe').decode().split()[0]==digest
        img=ssh(host,"docker inspect -f '{{.Image}}' dsv41-1017-exl3-tf").decode().strip()
        lanes=ssh(host,"docker exec dsv41-1017-exl3-tf sh -c 'printenv TF_DS_ENGRAM_LANES || true'").decode().strip()
        for name in ('train','transfer'):
            argv=f'{rank} /work/{name}.json'+(' two' if lanes=='2' else '')
            command=(f'docker run --rm --network none --memory 1g --volumes-from dsv41-1017-exl3-tf:ro '
                     f'-v "$HOME/{work}:/work:ro" --entrypoint /work/probe {img} {argv} 2>&1')
            res=subprocess.run(['/usr/bin/ssh','-oBatchMode=yes',host,command],capture_output=True)
            (r/f'{role}-{name}.log').write_bytes(res.stdout+res.stderr);res.check_returncode()
            samples=[json.loads(line) for line in res.stdout.splitlines() if line.startswith(b'{')]
            assert len(samples)==18 and all(x['checked']>0 for x in samples)
            write_json(r/f'{role}-{name}.json',samples)
        identity()
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,enumerate(hosts)))
    health=preflight(cfg)
write_json(r/'replay-build.json',dict(work=work,binary=digest,image=image,sources={n:hashlib.sha256(d).hexdigest() for n,d in files.items()},health=health))
