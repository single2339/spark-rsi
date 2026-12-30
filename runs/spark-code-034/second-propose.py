import json
from pathlib import Path
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
body=dict(model=cfg['model'],temperature=0,max_tokens=1500,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content="""Read the following 034 train-only measurement. Candidate rows are known at zero cost. Propose one causal attribution test for the one-pass target on identical actual rows: compare the current per-layer merged expert operation against separate prompt-row and future-row expert operations in the same full target forward. Keep cache positions, attention, token verification and all other work fixed. Collect expert gate/up, down and other CUDA times, and insist the separate executions produce the same native tokens. Note that split can be slower. Identify what would justify a deployable change rather than calling this a service speedup. Return JSON strings hypothesis, patch, falsification, decision. Limit to 160 words.\n"""+json.dumps(read(r/'selection.json')['data']['train']) )])
write_json(r/'second-input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:x=json.load(resp)
write_json(r/'second-response.json',x);s=x['choices'][0]['message']['content'].strip().removeprefix(chr(96)*3+'json').removesuffix(chr(96)*3).strip();write_json(r/'second-proposal.json',json.loads(s))
