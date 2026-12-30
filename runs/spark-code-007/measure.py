import json,statistics
from pathlib import Path
from spark_rsi.engine_code import CodeController,pair_lock,ssh
from spark_rsi.bench import benchmark
from spark_rsi.evolve import write_json
r=Path(__file__).parent;out=r/'measure'
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
prof=read('runs/spark-code-005/api-r3/protocol.json')['profile']
tasks=read('runs/spark-code-005/workloads.json')['train']
ref={t['id']:t for t in read('runs/spark-code-005/api-r3/train/0-baseline.json')['rows']}
h=read(r/'build-traced-v2/builds.json')['candidate']
def logs(c):
 result={}
 for host,role in c.nodes:
  s=ssh(host,'docker logs dsv41-1017-exl3-tf 2>&1 | grep -F group_layer || true')
  result[role]=[json.loads(l[l.index('{"group_layer"'):]) for l in s.splitlines() if '{"group_layer"' in l]
 return result
out.mkdir()
with pair_lock(),CodeController(cfg,out) as c:
 c.switch(prof,h)
 for host,role in c.nodes:
  assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==h[role]
 measurements=[]
 for i in range(4):
  a=logs(c);sample=benchmark(cfg,tasks,cfg['engine_client_policy']);b=logs(c)
  write_json(out/f'sample-{i}.json',sample)
  assert sample['metrics']['quality_pass_rate']==1 and not sample['faults']
  for t in sample['rows']:
   g=ref[t['id']]
   assert (t['engine']['token_sha'],t['usage'],t['finish_reason'])==(g['engine']['token_sha'],g['usage'],g['finish_reason'])
  samples={}
  for role,events in b.items():
   rows=events[len(a[role]):]
   write_json(out/f'{role}-{i}.json',rows)
   assert rows and len(rows)%42==0
   arm=[]
   for start in range(0,len(rows),42):
    batch=rows[start:start+42]
    assert [x['group_layer'] for x in batch]==list(range(42))
    assert all(x['input_rows']==batch[0]['input_rows'] and x['requests']==batch[0]['requests'] for x in batch)
    sums={k:sum(x['ms'][k] for x in batch) for k in batch[0]['ms']}
    assert min(sums[k] for k in ('attention','gate_up','down','gather_a','gather_m'))>0
    arm.append(dict(rows=batch[0]['input_rows'],requests=batch[0]['requests'],ms=sums))
   samples[role]=arm
  assert [(x['rows'],x['requests']) for x in samples['head']]==[(x['rows'],x['requests']) for x in samples['worker']]
  measurements.append(samples)
 write_json(out/'groups.json',measurements)
 for role in ('head','worker'):
  common=max({g['rows'] for rep in measurements for g in rep[role]},key=lambda n:sum(g['rows']==n for rep in measurements for g in rep[role]))
  xs=[g['ms'] for rep in measurements for g in rep[role] if g['rows']==common]
  d={k:statistics.mean(x[k] for x in xs) for k in xs[0]}
  print(role,common,len(xs),sorted(d.items(),key=lambda t:-t[1])[:8])
