import json,subprocess,statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.bench import preflight
from spark_rsi.engine_code import pair_lock,ssh
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
original=json.loads(Path('runs/spark-code-003/build/builds.json').read_text())['original']
def measure(item):
    role,host=item
    cmd='set -eu; umask 077; work=$(mktemp -d); trap \'rm -rf "$work"\' EXIT; cat > "$work/read.cu"; /usr/local/cuda/bin/nvcc -O3 -arch=sm_121 "$work/read.cu" -o "$work/read"; "$work/read"'
    result=subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',host,cmd],input=(r/'bandwidth.cu').read_bytes(),capture_output=True,check=True,timeout=120)
    d=json.loads(result.stdout);assert len(d['ms'])==11 and d['different']==0 and d['logical_bytes']>d['l2_bytes']
    d['median_gb_s']=d['logical_bytes']/1e6/statistics.median(d['ms'])
    assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==original[role]
    return role,d
with pair_lock():
    preflight(cfg)
    with ThreadPoolExecutor(2) as pool:results=dict(pool.map(measure,zip(('head','worker'),cfg['hosts'])))
    preflight(cfg)
write_json(r/'bandwidth.json',results)
print({k:v['median_gb_s'] for k,v in results.items()})
