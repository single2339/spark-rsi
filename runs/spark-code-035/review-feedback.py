"""Have the proposer revise a hypothesis that incorrectly credited target work to the draft."""
import json
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

r=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
prev=r.with_name('spark-code-034')
baseline=read(prev/'service-train/result.json')
features=read(r/'phases/train/result.json')['ranks']['head']['mean_ms']
gate=read(prev/'expert-comparison.json')['train']['ranks']['head']['0']['exclusive_expert_phases_ms']['gate_up']
ideal=read(prev/'expert-comparison.json')['train']['means']['joint']
review=dict(status='requires revision',accepted_service_candidate='035',budget_ms=baseline['original_5x_budget_ms'],
            ideal_free_draft_ms=ideal, gate_up_ms=gate, attention_ms=features['attention'],
            required_reduction_ms=ideal-baseline['original_5x_budget_ms'],
            reasons=['Gate and up have separate compressed weight matrices and separate input rotations. Packing does not remove their compulsory logical bytes.',
                     'The real free-proposal measurement still executed target routing, rotation and combination.',
                     'Attention is the largest non-expert interval. A latency percentage and a count of memory sectors cannot be compared directly.'])
write_json(r/'feedback-review.json',review)
cfg=read(Path('domains/spark/engine-config.json'))
src=Path('runs/spark-code-001/upstream/zig/src/families/dsv41')
s=(src/'exl3_experts.zig').read_text()
sample=s[s.index('    // gate and up: grid'):s.index('    // down: grid')]
q="""Revise your prior experiment after these concrete corrections. Give two independently falsifiable probes in priority order, the first for targeted gate/up data locality with unchanged required weight values and the second to disaggregate prompt.attention. Distinguish compulsory logical bytes, measured physical GPU cache fills, and elapsed time. Do not infer that the 5x target is feasible. An ordinary binary may advance on any positive paired mean only after quality, separate validation and fresh independent test. Cite concrete input buffers or calls from the source. Output short JSON strings 'gate_probe','attention_probe','decision','fivefold'. No percentage floors or estimates of an achieved service speedup."""
body=dict(model=cfg['model'],temperature=0,max_tokens=1900,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=q+'\n'+json.dumps(dict(review=review,previous=read(r/'feedback.json'),actual_code=sample,attention_calls=['wq_a/wkv','wq_b','kvSourceUpdate','indexer','sparseAttn','wo_a/wo_b'])))])
write_json(r/'revised-input.json',body)
with pair_lock():
    bench.preflight(cfg)
    with bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:
        raw=json.load(resp)
write_json(r/'revised-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith('```'):s=s.split('\n',1)[1].rsplit('```',1)[0]
v=json.loads(s)
assert all(isinstance(v.get(k),str) and v[k] for k in ('gate_probe','attention_probe','decision','fivefold'))
write_json(r/'revised-proposal.json',v)
