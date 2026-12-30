"""Feed measured training costs back to the proposer; no validation or test input is exposed."""
import json
from pathlib import Path

from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

r=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
base=r.with_name('spark-code-034')
service=read(base/'service-train/result.json')
detail=read(base/'expert-comparison.json')['train']['ranks']['head']['0']
phase=read(r/'phases/train/result.json')['ranks']['head']
data=dict(train_035_vs_023=read(r/'api/train/decision.json')['mean_gain'],incumbent_batch_ms=service['mean_ms'],
          budget_ms=service['original_5x_budget_ms'],expert_breakdown_ms=detail['exclusive_expert_phases_ms'],
          joint_target_ms=read(base/'expert-comparison.json')['train']['means']['joint'],
          joint_target_per_stage_ms=phase['mean_ms'],expert_compulsory_GB_per_rank=55.489,
          constraints='Four FIFO natural completions, identical greedy tokens, real proposals charged; one expert layer per rank needs over L2 capacity.',
          prior_trials='Per-request attention q_b batching preserved bits but lost on validation; ordinary 023 already groups four prompts for MoE. A basic expert prefetch was rejected. Native two-way EXL3 weights are already compressed.')
cfg=read(Path('domains/spark/engine-config.json'))
prompt="""For this two-Spark TensorFold engine, propose one reversible high-impact engine source experiment driven by the measured training numbers. Address both routed gate/up memory traffic and the most expensive non-expert interval. Name exact functions or buffers where known. Decide what to measure first and give a falsification criterion. Distinguish the cost of an ideal free proposer from an actual end-to-end gain. Consider a change to the data layout or loop order, not another tile size. Do not assume unknown hardware features, pre-known correct tokens at service, or benefit from a model change. Return short JSON strings 'mechanism','first_measurement','reject','fivefold'. No unmeasured speedup claims.\n"""
body=dict(model=cfg['model'],temperature=0,max_tokens=1600,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=prompt+json.dumps(data))])
write_json(r/'feedback-input.json',body)
with pair_lock():
    bench.preflight(cfg)
    with bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:
        raw=json.load(resp)
write_json(r/'feedback-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith('```'):s=s.split('\n',1)[1].rsplit('```',1)[0]
v=json.loads(s)
assert all(isinstance(v.get(k),str) and v[k] for k in ('mechanism','first_measurement','reject','fivefold'))
write_json(r/'feedback.json',v)
