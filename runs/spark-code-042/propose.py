import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
evidence=json.loads((r.parent/'spark-code-041/ablation-sync/result.json').read_text())['cases']['train']
lens=json.loads((r.parent/'spark-code-041/lens/result.json').read_text())['cases']['train']['4-rank32']
prompt=("Propose one testable TensorFold draft-engine source change on two GB10 GPUs. Our objective is 5x complete four FIFO requests vs the original engine and identical verified final outputs. All 40 original target layers are mandatory for final verification. In training "+str(evidence['row_slot_cases'])+" exact expert ablations permitted zero whole expert visits to be skipped while preserving the local result. A four-layer learned draft gave "+str(lens['total_accepted'])+" consecutive training tokens. Packed EXL3 trellis samples have no constant planes in 512-word pages. Consider a provisional drafter which keeps all attention/depth, the shared expert, and only K of six routed experts in every layer, recomputing routes from the reduced model's own residual. Choose a small grid including a full control, weight selection and normalization, a causal acceptance check with untouched control, and a cost rejection rule including mandatory target verification. Do not use answer strings or assert speedup from fewer weights. Use under 150 words total. Return a JSON object with keys mechanism, candidates, quality_gate, cost_gate.")
body=dict(model=cfg['model'],messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=1800,chat_template_kwargs={'thinking':False})
(r/'proposer-input.json').write_text(json.dumps(body,indent=2)+'\n')
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as f:ans=json.load(f)
(r/'response.json').write_text(json.dumps(ans,indent=2)+'\n')
txt=ans['choices'][0]['message']['content'].strip()
if txt.startswith(chr(96)*3):txt=txt.split('\n',1)[-1].rsplit(chr(96)*3,1)[0]
(r/'proposal.json').write_text(json.dumps(json.loads(txt),indent=2)+'\n')
