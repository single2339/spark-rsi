from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,subprocess
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
source=b'#include <cuda_runtime.h>\n'+(r/'shard.cu').read_bytes()+(r/'edges-main.cu').read_bytes()
def run(host):
    cmd='set -eu; d=$(mktemp -d); trap \'rm -rf "$d"\' EXIT; cat > "$d/test.cu"; /usr/local/cuda/bin/nvcc -O3 -arch=sm_121 "$d/test.cu" -o "$d/test"; "$d/test"'
    out=subprocess.run(['ssh','-o','BatchMode=yes',host,cmd],input=source,check=True,capture_output=True)
    result=json.loads(out.stdout);assert result==dict(rows=2413,vocab=129280,mismatches=0)
    return result
with pair_lock(),ThreadPoolExecutor(2) as pool:write_json(r/'edge-results.json',dict(zip(('head','worker'),pool.map(run,cfg['hosts']),strict=True)))
