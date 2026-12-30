from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
data=json.loads((r/'occupancy.json').read_text())['cases']['train']
data={k:v for k,v in data.items() if k!='layers'}
text=f"""Recommend an exact TensorFold prompt expert projection grid experiment. Real TP2 training route CTA counts: {data}. Work_list emits contiguous (expert,tile) entries, padded with a sentinel. Gate/up uses 64-row tiles, down 32. We can read 385 per-expert counts once per prompt layer, pay actual stream synchronization, compute sum ceil(count/tile) and pass both live counts to their own projection kernels and the list generator. No routing or kernel arithmetic changes. Propose mechanism and falsification including the sync cost and quality shadow. Return JSON keys mechanism, tradeoff, check. No invented speedup."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=text)],temperature=0,max_tokens=900,chat_template_kwargs={'thinking':False})
write_json(r/'proposer-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,150) as f:resp=json.load(f)
write_json(r/'response.json',resp)
v=resp['choices'][0]['message']['content'].strip()
if v.startswith(chr(96)*3):v=v.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
write_json(r/'proposal.json',json.loads(v))
