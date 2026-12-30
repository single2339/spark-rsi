import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
review=read(r.parent/'next-review.json')
q="""Revise your rejected first-token proposal using these training observations. For the target verify grouped_cp experts only, current grid X is min(R*slots, ex.count). The router sends six selected IDs per row plus one common shared ID in slot 7. 035 TP2 has R<=20, ex.count=385 and slots=7. sc.count is a device-resident list cardinality. Propose the exact Zig expression for a conservative X extent that drops definitely empty blocks without a GPU-to-host read. Give necessary scope/checks (unrelated drafters and scratch layout must be unchanged), a paired native correctness and timing gate, and limits. No test data are supplied. Return a JSON object containing strings expression, preconditions, check, limit, under 120 words. Training evidence follows:\n"""+json.dumps(review)
body=dict(model=cfg['model'],temperature=0,max_tokens=750,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=q)])
write_json(r/'input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,130) as resp:answer=json.load(resp)
s=answer['choices'][0]['message']['content'].strip()
write_json(r/'response.json',answer)
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
proposal=json.loads(s);assert {'expression','preconditions','check','limit'}<=proposal.keys()
write_json(r/'proposal.json',proposal)
