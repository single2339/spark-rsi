from pathlib import Path
import json,sys,subprocess
from spark_rsi.engine_code import pair_lock,phase_profile
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
out=r/'measure'
try:
    with pair_lock():
        phase_profile(cfg,read('runs/spark-code-012/workloads.json')['train'],read('runs/spark-code-012/profile.json'),out,read(r/'trace-final.json')['sha256'],expert_markers=False)
finally:
    if (out/'engine-transaction.json').exists():
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-013/measure'],check=True)
