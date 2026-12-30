from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import json, subprocess, sys, time
from spark_rsi.bench import preflight, request_task
from spark_rsi.engine_code import compare_builds, pair_lock, CodeController, measure_grouped, ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def restored(out):
    if (out/"engine-transaction.json").exists():
        subprocess.run([sys.executable,"runs/spark-code-009/verify_restore.py","../spark-code-023/"+out.name],check=True)

cfg=read("domains/spark/engine-config.json")
tasks=read(r/"workloads.json")
base=read("runs/spark-code-012/profile.json")
trial=read("runs/spark-code-011/profile.json")
m=read(r/"build/builds.json")
m["parent"]=read("runs/spark-code-022/build/builds.json")["candidate"]
m["parent_verify_grouped_prefill"]=True
if not (r/"api").exists():
    with pair_lock():
        preflight(cfg)
        for split in ("validation","test"):
            with ThreadPoolExecutor(4) as pool:
                rows=list(pool.map(lambda t:request_task(cfg,t,time.monotonic()),tasks[split]))
            write_json(r/("original-quality-"+split+".json"),rows)
            assert all(row["ok"] for row in rows),[(row["id"],row["text"]) for row in rows if not row["ok"]]
    try:
        with pair_lock():
            compare_builds(cfg,tasks,base,m,r/"api",4,candidate_profile=trial)
    finally:restored(r/"api")
d=read(r/"api/decision.json")
assert d["status"]=="restored"
if d["recommended"]=="candidate":
    out=r/"original-audit";out.mkdir()
    try:
        with pair_lock(),CodeController(cfg,out) as c:
            class Arm:
                def apply(self,p):
                    label=p["build"]
                    c.switch({k:v for k,v in p.items() if k!="build"}, "original" if label=="original" else m[label])
                    for node,role in c.nodes:
                        assert ssh(node,"docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe").split()[0]==m[label][role]
            write_json(out/"protocol.json",dict(tasks=tasks["test"],original=c.baseline,candidate=trial,repeats=4))
            compare_engines(Arm(),cfg,tasks["test"],{**c.baseline,"build":"original"},{**trial,"build":"candidate"},out,4,measure=partial(measure_grouped,controller=c,out=out))
    finally:restored(out)
