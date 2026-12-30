"""Distill a training-only falsifier for a full-target-verification drafter."""
import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
budget=read(r/'expert-budget.json')['fractions']
evidence={k:{i:v for i,v in arm.items() if i!='per_round'} for k,arm in budget.items()}
evidence['single_draft_bound']=read(r/'one-token-bound.json')
evidence['previous_proposal']=read(r/'feedback.json')
q="""You propose the next RSI TensorFold experiment. The user accepts any positive paired gain passing all gates; each experiment need not itself reach fivefold. The fivefold target still needs a large reduction in work. Failure of the separate Engram experiment does not block another source edit on parent 023. Measure speculative alternatives without weakening final target verification. Training trace below has 13 native verification rounds in an older 16-row configuration. The largest current four-request prompt prefill alone costs 658 ms for the batch vs a 349 ms total target, and current 023 achieves excellent DSpark draft acceptance. Consider DraftExpert (arXiv:2607.24434) or a training-free restricted-expert draft producing a first candidate before full target prefill, reusing TensorFold's unchanged target to verify it. The diagnostic assumes known true per-layer routes. Constrain a causal drafter to information available before the target call (no ground truth, no future routing, no prior answers). Explain what held prefix state is available and which scratch KV must be discarded on mismatch. State reject_if even if prediction accuracy is high but two passes cost too much. The new single_draft_bound grants a free perfect single-token draft, caps each verification wave at two rows per stream, and already exceeds the fivefold budget at peak bandwidth. Reject that sole-drafter design. Preserve the already verified adaptive multi-token draft. For the next useful experiment, consider extending its existing draft or reducing target work without changing outputs. Already tested: simple recycled tokens, branch scoring, Jacobi, identical-prefix skip, and expert tiling. Propose one distinct cheap measurement or explicitly reject the measured mechanisms; never claim 5x from a microbenchmark. Return only JSON with five string fields decision, mechanism, causal_inputs, first_measurement, reject_if. Each under 50 words."""
body=dict(model=cfg['model'],temperature=0,max_tokens=1200,chat_template_kwargs=dict(thinking=False),messages=[dict(role='user',content=q+'\n'+json.dumps(evidence))])
write_json(r/'revised-input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:raw=json.load(resp)
write_json(r/'revised-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert all(isinstance(v.get(k),str) for k in ('decision','mechanism','causal_inputs','first_measurement','reject_if'));write_json(r/'revised-next.json',v)
