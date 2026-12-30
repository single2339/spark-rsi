import json,sys
from pathlib import Path
from spark_rsi.engine_code import phase_profile,pair_lock
def load(p): return json.loads(p.read_text())
r=Path(__file__).parent
cfg=load(Path('domains/spark/engine-config.json'))
prof=load(Path('runs/spark-engine-graphs-zero-002/recommended-engine-profile.json'))
kind='train'; target=r/('profile-'+sys.argv[1]); prof['round_rows']=int(sys.argv[1])
refs,requests = {'train':('runs/spark-code-003/experiment-r2/train/0-baseline.json','runs/spark-code-003/workloads-r2.json'),'transfer':('runs/spark-code-004/transfer/reference.json','runs/spark-code-004/transfer-tasks.json')}[kind]
with pair_lock(): phase_profile(cfg, load(Path(requests))['train'],prof,target,load(Path('runs/spark-code-005/trace-build.json'))['sha256'])
raw=load(target/'profile.json')
ref={t['id']:t for t in load(Path(refs))['rows']}
actual={t['name']:t for t in raw['head'] if 'reply' in t}
assert ref.keys()==actual.keys()
for role,logs in raw.items():
 assert any(x.get('group_prefill')==len(ref) for x in logs),role
checks={k: bool(a['ok'] and a['engine']['token_sha']==actual[k]['token_sha'] and a['usage']['completion_tokens']==actual[k]['tokens'] and a['finish_reason']==actual[k]['reason']) for k,a in ref.items()}
(target/'quality.json').write_text(json.dumps(checks,indent=2)+'\n')
assert all(checks.values()),checks
