from pathlib import Path
import json
from spark_rsi.engine_code import pair_lock,phase_profile
def read(p):return json.loads(Path(p).read_text())
r=Path(__file__).parent
cfg=read('domains/spark/engine-config.json')
with pair_lock():
    phase_profile(cfg,read(r/'workloads.json')['train'],read(r/'profile.json'),r/'replay',read(r/'trace-build.json')['sha256'],expert_markers=False)
