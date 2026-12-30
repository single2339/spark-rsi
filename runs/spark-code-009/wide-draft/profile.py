from pathlib import Path
import json
from spark_rsi.engine_code import pair_lock,phase_profile
def read(p):return json.loads(Path(p).read_text())
r=Path(__file__).parent
cfg=read('domains/spark/engine-config.json')
tasks=read('runs/spark-code-009/workloads.json')['train']
settings=read('runs/spark-code-006/routes-16/protocol.json')['profile']
with pair_lock():
    phase_profile(cfg,tasks,settings,r/'measure',read(r/'trace-build.json')['sha256'],expert_markers=False)
