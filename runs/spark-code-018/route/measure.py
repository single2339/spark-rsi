from pathlib import Path
import json,sys,subprocess
from spark_rsi.engine_code import pair_lock,phase_profile
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
qs=read('runs/spark-code-012/workloads.json')['train'];out=r/'measure'
try:
 with pair_lock():phase_profile(cfg,qs,read('runs/spark-code-012/profile.json'),out,read(r/'trace-build.json')['sha256'],expert_markers=False)
finally:
 if (out/'engine-transaction.json').exists():subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-018/route/measure'],check=True)
a=read(out/'profile.json');ref=read('runs/spark-code-013/measure/profile.json')
def replies(a):return {x['name']:x['reply'] for x in a['head'] if 'reply' in x}
assert len(replies(a))==4 and replies(a)==replies(ref)
layers=[[x for x in a[k] if 'gate_traffic_layer' in x] for k in ['head','worker']]
assert layers[0]==layers[1] and [x['gate_traffic_layer'] for x in layers[0]]==list(range(40))
x=layers[0]
assert all(k['sparse_tiles']+k['dense_tiles']==k['live_tiles'][2] and k['live_tiles'][1]==k['sparse_tiles']+2*k['dense_tiles'] for k in x)
s={k:[sum(i[k][j] for i in x) for j in range(3)] for k in ['bytes','shared_bytes','live_tiles']}
s.update({k:sum(i[k] for i in x) for k in ['sparse_tiles','dense_tiles','grid16','grid32']})
(r/'summary.json').write_text(json.dumps(s,indent=2)+'\n');print(s)
