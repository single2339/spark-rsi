import json
from pathlib import Path
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
s=read(r.with_name('spark-code-034')/'selection.json')['data']['train']
body=dict(model=cfg['model'],temperature=0,max_tokens=800,chat_template_kwargs={'thinking':False},
 messages=[dict(role='user',content="""Return JSON strings mechanism, change, reject, fivefold, at most 120 words. 034 showed a 16-row vs one-row native vocabulary head helped in an oracle. Propose a real ordinary service patch for 023 on two Spark TP2. For groups of 2-4 text requests with greedy sampling, collapse each real prompt's last hidden row, project the few rows jointly with the native EXL3 head, and gather rank-local vocabulary columns in rank order. Preserve independent KV and DSpark absorption. Verify all ordinary native output tokens, compare train/validation/fresh independent service goodput, and rollback on failure. Is fivefold demonstrated? Training data: """+json.dumps(s))])
write_json(r/'proposer-input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:x=json.load(resp)
write_json(r/'response.json',x);value=x['choices'][0]['message']['content'].strip().removeprefix(chr(96)*3+'json').removesuffix(chr(96)*3).strip()
v=json.loads(value);assert all(isinstance(v.get(k),str) for k in ('mechanism','change','reject','fivefold'));write_json(r/'proposal.json',v)
