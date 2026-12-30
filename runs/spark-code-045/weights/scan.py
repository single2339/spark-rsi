"""Check the scan on a known file, then read only the selected weight extents on each idle Spark."""
from concurrent.futures import ThreadPoolExecutor
import json,shlex,subprocess
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
def remote(h,cmd,**opts):
    return subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',h,cmd],check=True,**opts)
def run(it):
    rank,h=it
    name=remote(h,'mktemp -d .local/state/spark-rsi/weight-dictionary-XXXXXXXX',capture_output=True,text=True).stdout.strip()
    assert name.startswith('.local/state/spark-rsi/weight-dictionary-')
    (r/f'work-{rank}.txt').write_text(name+'\n')
    for x in ('distinct.cc','segments.py','masks.json'):
        remote(h,f'cat > {name}/{x}',input=(r/x).read_bytes())
    remote(h,f'g++ -O3 -march=native -std=c++20 {name}/distinct.cc -o {name}/distinct')
    fixture="""from pathlib import Path
d=Path.cwd()
a,b,c=[bytes([v])*16 for v in (1,2,3)]
x=a+b;y=b+c;z=c+a
p=d/'sample.bin';p.write_bytes(bytes(32)+x+y+x+bytes(16)+z+y+bytes(4096))
(d/'small.tsv').write_text(str(p)+'\\n0 32 96\\n1 144 64\\n')
"""
    remote(h,f'cd {name} && python3 -',input=fixture.encode())
    out=remote(h,f'cd {name} && ./distinct small.tsv fixture',capture_output=True,text=True)
    check=[json.loads(l) for l in out.stdout.splitlines()]
    assert [(v['bytes'],v['fp16'],v['fp32']) for v in check[:-1]]==[(96,3,2),(64,3,2)]
    assert (check[-1]['total_bytes'],check[-1]['global_fp16'],check[-1]['global_fp32'])==(160,3,3)
    write_json(r/f'fixture-{rank}.json',check)
    remote(h,f'python3 {name}/segments.py {rank} {name}')
    with (r/f'scan-{rank}.jsonl').open('w') as log:
        remote(h,f'ulimit -v 2900000 && cd {name} && nice -n 12 ionice -c 3 ./distinct extents',stdout=log,timeout=1800)
with pair_lock():
    health=preflight(cfg)
    assert all(gib>4 for gib in health['available_gib'].values())
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,enumerate(cfg['hosts'])))
    write_json(r/'health-after-scan.json',preflight(cfg))
