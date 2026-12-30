import hashlib,json
from pathlib import Path
import spark_rsi.engine_code as code
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
prof=read('runs/spark-engine-graphs-zero-002/recommended-engine-profile.json')
recipe=read(r/'service-recipe.json')
assert hashlib.sha256((r/'service.patch').read_bytes()).hexdigest()==recipe['sha256']
with code.pair_lock():
    out=r/'service-builds.json'
    manifest=code.stage_build(cfg,recipe['work'],r/'service.patch',out,verify_grouped_prefill=True)
    assert manifest['original']==read('runs/spark-code-003/build/builds.json')['original']
    code.compare_builds(cfg,read(r/'workloads.json'),prof,manifest,r/'api-r3',4)
