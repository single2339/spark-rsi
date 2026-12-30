from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight,request_task
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
splits=json.loads((r/'workloads.json').read_text())
with pair_lock():
    preflight(cfg)
    for name in ('validation','test'):
        with ThreadPoolExecutor(4) as pool:rows=list(pool.map(lambda t:request_task(cfg,t,time.monotonic()),splits[name]))
        write_json(r/f'original-quality-{name}.json',rows)
        print(name,[(x['id'],x['ok'],x.get('text','')[:80]) for x in rows],flush=True)
