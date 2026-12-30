import json
from pathlib import Path
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
body=dict(model=cfg['model'],temperature=0,max_tokens=1500,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content="""Propose a training-only TensorFold GB10 TP2 target feasibility probe. The 023 free perfect 48-row drafter still used 1109 ms (477 ms target verify) for 4 requests, budget 348.6 ms. Previous joint attempt put only 98 of 152 true inputs into a capped 512-row prefill, not the entire answer. Current native chunk capacity is 2048. Design a one-pass prompt plus all 152 non-EOS proposals, a batched vocabulary head vs single-position head, end-to-end target token checks and a deliberately wrong proposal control. Insist on the original prompt replay boundary, never count an oracle as service goodput, and identify a test for the expert traffic overlap. Limit your entire reply to 150 words. Return JSON with strings hypothesis, patch, falsification, decision.""" )])
write_json(r/'input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:x=json.load(resp)
write_json(r/'response.json',x);s=x['choices'][0]['message']['content'].strip().removeprefix(chr(96)*3+'json').removesuffix(chr(96)*3).strip();write_json(r/'proposal.json',json.loads(s))
