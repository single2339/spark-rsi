import json,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
def sample(rank):
    return json.loads(subprocess.check_output(['/usr/bin/ssh','-oBatchMode=yes','-oStrictHostKeyChecking=yes',cfg['hosts'][rank],'python3 - '+str(rank)],input=(r/'trellis-sample.py').read_bytes()))
with pair_lock():
    preflight(cfg)
    with ThreadPoolExecutor(2) as pool: rows=list(pool.map(sample,range(2)))
    preflight(cfg)
write_json(r/'trellis.json',rows)
for row in rows:
    print(row['rank'],row['bytes'],row['byte_entropy_bits'],sum(x['optimistic_best_with_raw'] for x in row['totals'].values())/row['bytes'])
