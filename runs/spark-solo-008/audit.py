from concurrent.futures import ThreadPoolExecutor
import hashlib,json,subprocess,sys,tarfile,tempfile
from pathlib import Path
from package import device,r
from build import cfg,ssh
from spark_rsi.evolve import write_json
arm=sys.argv[1];source=device(arm);tag=hashlib.sha256(source.encode()).hexdigest()[:16]
def audit(host):
    work=f'.local/state/spark-rsi/group-audit-{tag}'
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        (p/'reference.cuh').write_text((r/'prep-reference.cuh').read_text().replace('namespace tf_small_prep','namespace tf_reference'))
        (p/'candidate.cuh').write_text(source)
        (p/'audit.cu').write_bytes((r/'audit.cu').read_bytes())
        with tempfile.TemporaryFile() as archive:
            with tarfile.open(fileobj=archive,mode='w') as f:
                for x in p.iterdir():f.add(x,arcname=x.name)
            archive.seek(0)
            subprocess.run(['ssh',host,f'mkdir -p {work} && tar -xf - -C {work}'],stdin=archive,check=True)
    image=ssh(host,"docker image inspect --format '{{.Id}}' local/tensorfold-native-cuda-fix:20261028-r2").strip()
    result=ssh(host,f'docker run --rm --network none --gpus all -v "$HOME/{work}:/work" -w /work --entrypoint sh {image} -c "/usr/local/cuda/bin/nvcc -arch=sm_121 -O3 audit.cu -o audit && ./audit"',timeout=180)
    return json.loads(result.strip().splitlines()[-1])
with ThreadPoolExecutor(2) as pool:
    res=dict(zip(cfg['hosts'],pool.map(audit,cfg['hosts'])))
assert all(x=={'cases':48,'equal':True} for x in res.values())
write_json(r/arm/'audit.json',res)
