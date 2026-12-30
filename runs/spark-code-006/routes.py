from pathlib import Path
import json,sys
from spark_rsi.engine_code import phase_profile,pair_lock
r=Path(__file__).parent
def rd(p):return json.loads(Path(p).read_text())
n=int(sys.argv[1]);cfg=rd('domains/spark/engine-config.json');prof=rd('runs/spark-code-005/train/protocol.json')['profile'];out=r/f'routes-{n}'
tasks=rd(r/'workloads.json')['train']
with pair_lock():
 phase_profile(cfg,tasks,{**prof,'round_rows':n},out,rd(r/'trace-build.json')['sha256'],expert_markers=False)
raw=rd(out/'profile.json')
gold={t['name']:t['reply'] for t in rd('runs/spark-code-005/train/profile.json')['head'] if 'reply' in t}
assert {t['name']:t['reply'] for t in raw['head'] if 'reply' in t}==gold
summary={}
for role,log in raw.items():
 rows=[t for t in log if 'decode_route' in t]
 clocks=next(t['round_clock_us'] for t in log if 'round_clock_us' in t)
 assert len(rows)==40*clocks['rounds']
 groups=[]
 for i in range(0,len(rows),40):
  group=rows[i:i+40]
  assert [t['decode_route'] for t in group]==list(range(40)) and len({t['rows'] for t in group})==1
  sums={k:sum(t[k] for t in group) for k in ('gate_up','down','separate','adjacent')}
  assert sums['adjacent'] <= sums['gate_up']+sums['down'] <= sums['separate']
  groups.append({'rows':group[0]['rows'],**sums})
 summary[role]=dict(rounds=groups,**{k:sum(g[k] for g in groups) for k in sums})
assert summary['head']==summary['worker']
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(n, {k:round(v/1e9,3) for k,v in summary['head'].items() if k!='rounds'}, [g['rows'] for g in summary['head']['rounds']])
