import json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from spark_rsi.bench import preflight,request_task
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
tasks=json.loads((r/'workloads.json').read_text())
with pair_lock():
    preflight(cfg)
    for split in ('validation','test'):
        with ThreadPoolExecutor(4) as pool: rows=list(pool.map(lambda task: request_task(cfg,task,time.monotonic()),tasks[split]))
        write_json(r/('original-quality-'+split+'.json'),rows)
        print(split,[(row['id'],row['ok']) for row in rows])
