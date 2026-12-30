"""Use the same 20-row engine profile on either side of the attention comparison."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,time,json
from spark_rsi.bench import preflight,request_task
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
cfg=json.loads(Path("domains/spark/engine-config.json").read_text())
tasks=json.loads((r/"workloads.json").read_text())
with pair_lock():
    preflight(cfg)
    for split in ("validation","test"):
        with ThreadPoolExecutor(4) as pool:rows=list(pool.map(lambda t:request_task(cfg,t,time.monotonic()),tasks[split]))
        write_json(r/("original-quality-"+split+".json"),rows)
        assert all(x["ok"] for x in rows),[(x["id"],x["text"]) for x in rows if not x["ok"]]
try:
    subprocess.run([sys.executable,"-m","spark_rsi.engine_code","compare","--builds",str(r/"build/builds.json"),"--parent-builds","runs/spark-code-023/build/builds.json","--profile","domains/spark/patches/grouped-gather-adaptive-draft/profile.json","--tasks",str(r/"workloads.json"),"--repeats","4","--out",str(r/"api")],check=True)
finally:
    if (r/"api/engine-transaction.json").exists():
        subprocess.run([sys.executable,"runs/spark-code-009/verify_restore.py","../"+r.name+"/api"],check=True)
