from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,statistics,time
from spark_rsi.bench import preflight,request_task
from spark_rsi.engine_code import CodeController,pair_lock,grouped_dispatch,ssh
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
tasks=read(r/'workloads.json')['train']
ref={x['id']:x for x in read('runs/spark-code-005/api-r3/train/0-baseline.json')['rows']}
m=read('runs/spark-code-005/service-builds.json')
base=read('runs/spark-code-005/api-r3/protocol.json')['profile']
out=r/'budget';out.mkdir()
with pair_lock(),CodeController(cfg,out) as c:
 for label,profile,v in [('production',c.baseline,'original'),('accepted',base,m['candidate'])]:
  c.switch(profile,v)
  for host,role in c.nodes:
   expected=m['original' if label=='production' else 'candidate'][role]
   assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==expected
  def run(full):
   preflight(cfg)
   before=grouped_dispatch(c.nodes) if label=='accepted' else None
   start=time.monotonic()
   with ThreadPoolExecutor(4) as pool:
    rows=list(pool.map(lambda t:request_task(cfg,t if full else dict(t,max_tokens=1),start),tasks))
   elapsed=time.monotonic()-start
   groups={}
   if before is not None:
    after=grouped_dispatch(c.nodes)
    groups={k:v[len(before[k]):] for k,v in after.items()}
    assert groups['head'] and groups['head']==groups['worker']
   for row in rows:
    gold=ref[row['id']]
    assert row['usage']['prompt_tokens']==gold['usage']['prompt_tokens'] and row['usage']['prompt_tokens_details']==gold['usage']['prompt_tokens_details']
    if full:assert row['ok'] and row['engine']['token_sha']==gold['engine']['token_sha']
    else:assert row['usage']['completion_tokens']==1 and gold['text'].startswith(row['text'])
   return dict(full=full,elapsed=elapsed,rows=rows,groups=groups)
  run(True);run(False)
  pairs=[]
  for i in range(4):
   for full in ([True,False] if i%2==0 else [False,True]):pairs.append(run(full))
  write_json(out/(label+'.json'),dict(samples=pairs,full_median=statistics.median(x['elapsed'] for x in pairs if x['full']),
             one_median=statistics.median(x['elapsed'] for x in pairs if not x['full'])))
