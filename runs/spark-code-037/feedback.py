"""Refresh the search with a measured budget and ordinary-service training feedback."""
import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

r=Path(__file__).parent;other=r.with_name('spark-code-036')
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
budget=read(other/'budget.json')['cases']['train']
old=read('runs/spark-code-034/expert-comparison.json')['train']['ranks']['head']
service=read(r/'api/train/decision.json')
data=dict(goal_ms=budget['fivefold_budget_ms'],oracle_ms=budget['ideal_proposer_target_ms'],remaining_even_if_gate_and_output_free_ms=budget['estimated_remaining_if_gate_and_output_free_ms'],
         joint_expert_ms=old['0']['diagnostic_profiled_expert_ms'],separate_expert_ms=old['1']['diagnostic_profiled_expert_ms'],
         attention_projections_ms=budget['input_projection_ms']+budget['output_projection_ms'],normal_service_train_paired_mean=service.get('mean_gain'),
         expert_bytes_joint_per_rank=55489167360,reported_packed_weights_all_layers_per_rank=65383464960,public_code='TensorFold EXL3, two GPUs in one tensor-parallel group')
data['ordinary_035_first_content'] = read(r/'first-token-budget.json')
q="""Give ONE new falsifiable, high-leverage two-Spark engine research experiment for ordinary native service, using only this train evidence. Preserve four FIFO independent requests and exact complete tokens, including EOS and normal sampling fallback. This is a high bar: even with a free correct proposal this target forward exceeds the entire fivefold budget. Avoid another standalone tile tweak, changing client concurrency, answer caches, a longer draft alone, or claiming a fivefold speedup. Existing evidence: naive global early exit <=24 layers failed native top1; packing prompt and continuation expert rows together is already the fastest joint arrangement; ordinary grouped output projections lost on training. Propose a mechanism addressing more than one major interval, e.g. measured resource overlap between separate request cohorts with actual weight reuse cost included, a partial representation change with exact fallback, or a better concrete alternative. Specify what to record on real tokens, the smallest code path, a numerical falsification test using units of milliseconds, and the gate to retaining a patch. Do not assume overlap removes all work. JSON strings hypothesis, first_probe, falsify, retention. Limit 170 words.\n"""
body=dict(model=cfg['model'],temperature=0,max_tokens=1800,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=q+json.dumps(data))])
write_json(r/'feedback-input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:raw=json.load(resp)
write_json(r/'feedback-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s)
assert all(isinstance(v.get(k),str) for k in ('hypothesis','first_probe','falsify','retention'))
write_json(r/'next-proposal.json',v)
