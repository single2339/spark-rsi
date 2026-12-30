import json
from pathlib import Path
from spark_rsi.engine_code import compare_builds,pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
base=read('runs/spark-code-010/profile.json')
suggestion=read(r/'proposal.json')
candidate={**base,'round_rows':suggestion['round_rows']}
write_json(r/'profile.json',candidate)
m=read(r/'build/builds.json')
parent=read('runs/spark-code-008/build/builds.json')
m['parent']=parent['candidate'];m['parent_verify_grouped_prefill']=True
with pair_lock():
    compare_builds(read('domains/spark/engine-config.json'),read(r/'workloads.json'),base,m,r/'api',5,candidate_profile=candidate)
