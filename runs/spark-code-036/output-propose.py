from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
stage=read(r/'attention/train/attention.json')['head']
q="""Return JSON strings 'change','scope','quality','reject'. From these native measured training costs, propose a real two-GPU TensorFold source patch at attention output. Merge the already causal, RoPE-adjusted per-request attention output rows into one packed sequence for wo_a and wo_b. Leave separate KV, replay cuts, attention, rank order, per-request gather and hidden states intact. Native matrix dispatch depends on row count; numerical differences must go through full ordinary service parity. No teacher tokens at service. Consider projection launch savings and movement or loss from crossing 128 rows. Main metric is four FIFO natural completions and identical goodput gates. Keep positive paired mean threshold; do not invent gains.\n"""
body=dict(model=cfg['model'],temperature=0,max_tokens=1400,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=q+json.dumps(stage))])
write_json(r/'output-input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:raw=json.load(resp)
write_json(r/'output-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert all(isinstance(v.get(k),str) for k in ('change','scope','quality','reject'));write_json(r/'output-proposal.json',v)
