"""Training-only RSI feedback on the short-context indexer."""
import json
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import http_json,preflight
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
state=read(r/'api/decision.json');assert state['status']=='restored'
evidence=dict(engram={k:v for k,v in state.items() if k in ('train','validation')},reader=read(r/'replay-result.json')['train'],scales={'pairs_per_rank':15400,'identical_blocks':0},index=read(r/'indexer/train/result.json'))
q="""Given this training profile, choose a concrete subsequent TensorFold source edit or reject it. The existing decode path sometimes uses e.ops.iotaVis when short contexts select all keys. The prefill indexer usually computes query projection, scores and top-k. The diagnostic compared complete native prefill CIDX and iotaVis for each actual row. Distinguish the measured branches, absent branches and candidate_source side effects. Distinguish total observed isolated time vs maximum fivefold budget (349 ms end to end on original training cohort). Preserve score-based long-context fallback, all index-key cache writes for later long decoding, selection order, candidate pool, quality, rollback. Choose a small patch with a concrete guard. Do not infer fivefold from local speedup. Return JSON containing edit, guard, evidence, disqualifier, verification. Each field must be a single short string under 50 words. No code blocks. Do not use independent data."""
body=dict(model=cfg['model'],temperature=0,max_tokens=1800,chat_template_kwargs=dict(thinking=False),messages=[dict(role='user',content=q+'\n'+json.dumps(evidence))])
write_json(r/'next-input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:raw=json.load(resp)
write_json(r/'next-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert all(key in v for key in ('edit','guard','evidence','disqualifier','verification'));write_json(r/'next-proposal.json',v)
