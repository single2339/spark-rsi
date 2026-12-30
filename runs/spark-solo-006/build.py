import hashlib, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.engine_code import compile_patch, ssh
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
def build(arm):
    d=r/arm; head=cfg['hosts'][0]
    patch=(d/'candidate.patch').read_bytes()
    meta=json.loads((d/'proposal.json').read_text())
    digest=hashlib.sha256(patch).hexdigest()
    assert digest==meta['patch_sha256']
    image=ssh(head,"docker image inspect --format '{{.Id}}' local/tensorfold-native-cuda-fix:20261028-r2").strip()
    work=f'.local/state/spark-rsi/solo006-{digest[:20]}'
    def head_build():
        # Each rank builds the executable it actually serves.
        src='.local/state/spark-rsi/solo006-origin'
        for name,checksum in meta['source_files'].items():
            assert ssh(head,f'sha256sum {src}/{name}').split()[0]==checksum
        ssh(head,f'mkdir -p {work} && cp -a --reflink=auto {src} {work}/src')
        subprocess.run(['ssh',head,f'cd {work}/src && git apply -'],input=patch,check=True)
        cmd=f'docker run --rm --network none --cpus 3 --memory 4g -v "$HOME/{work}:/work" --entrypoint /bin/sh {image} -c "cd /work/src && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast --prefix /work/out -j2 native"'
        with (d/'head-build.log').open('wb') as log:
            subprocess.run(['ssh',head,cmd],stdout=log,stderr=subprocess.STDOUT,check=True)
        file=f'{work}/out/native/bin/tensorfold-native'
        binary=ssh(head,f'sha256sum {file}').split()[0]
        dest=f'.local/state/spark-rsi/builds/{binary}'
        ssh(head,f'mkdir -p {dest} && install -m 0555 {file} {dest}/tensorfold-native && sha256sum {dest}/tensorfold-native')
        return dict(host=head,image=image,binary=binary,source_patch=digest)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut=pool.submit(head_build)
        manifest=compile_patch(cfg,d,d/'build')
        h=fut.result()
    manifest['worker_built_head']=manifest['candidate']['head']
    manifest['candidate']['head']=h['binary']
    write_json(d/'build/head-build.json',h)
    write_json(d/'build/builds.json',manifest)
