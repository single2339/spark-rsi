import json, time,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.bench import http_json,request_task,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
tasks=read('runs/spark-code-039/workloads.json')['test']
write_json(r/'independent-tasks.json',tasks)
with pair_lock():
 preflight(cfg)
 with ThreadPoolExecutor(4) as pool:rows=list(pool.map(lambda t:request_task(cfg,t,time.monotonic()),tasks))
 write_json(r/'original-quality.json',rows)
 req=[]
 for t,x in zip(tasks,rows):
    assert x['ok'] and x['finish_reason']=='stop',(x['id'],x['text'])
    with http_json(cfg['endpoint']+'/tokenize',dict(model=cfg['model'],messages=[dict(role='user',content=t['prompt'])],chat_template_kwargs={'thinking':False},add_generation_prompt=True)) as resp:ids=json.load(resp)['tokens']
    req.append(dict(name=t['id'],prompt=ids,max_tokens=t['max_tokens'],expect_sha=x['engine']['token_sha']))
profile=read('runs/spark-code-032/wide/train-protocol.json')['profile'];profile['drafts']=1
ref=read('runs/spark-code-031/clock/trace-build.json')['sha256']
out=r/'independent-reference'
write_json(r/'independent-reference-protocol.json',dict(binary=ref,requests=req,profile=profile))
replay(cfg,profile,ref,req,out)
answers={x['name']:x for l in (out/'head.log').read_text().splitlines() if l.startswith('{') and 'reply' in (x:=json.loads(l))}
assert len(answers)==len(req) and all(x['equal'] and x['reason']=='stop' and x['reply'][-1]==1 for x in answers.values())
write_json(r/'independent-input.json',[dict(**q,oracle=answers[q['name']]['reply']) for q in req])
