"""Record the local RSI's response to training data after the second service experiment."""
import json
from pathlib import Path
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
prev=r.with_name('spark-code-032')
w=read(prev/'wide/train/result.json')['means']['48']
data=dict(training_paired_mean=read(r/'api/train/decision.json')['mean_gain'], training_goal_ms=348.6007,
          oracle_with_real_target=w, observed_routes=read(r/'route-wide/train/result.json'),
          lower_bound=read(r/'cut-floor-wide-routes.json'), prior_prefix_experiment=read(r.with_name('spark-code-019')/'prefix/tail-results.json'),
          unchanged_model_drafter_taps=[37,38,39], input_copy_bound=read(prev/'lookup.json')['cases']['8'])
q="""Plan one next *training-only* feasibility probe, as a JSON object with short strings revise, next_probe, required_evidence, fivefold_status. Do not use holdouts, output caching, lower the quality gate, or report a fivefold speedup. Current candidate groups short-request wq_b; do not select it for deployment (separate evaluator). The cap-48 separate-phase bandwidth calculation is conditional on observed same routes, all native packed selected projections and peak bandwidth with cache credits. Both target prefill and decode by themselves exceed the full goal in hardware. Propose a specific experimental change that could reduce both costs, or specify precisely which missing input would justify the next expensive build and why. The installed DSpark reads near-final layers; earlier trials already combined 98 known correct future rows with target prompt and verified outputs. Do not repeat the same oracle, generic grouped attention, or a claimed exact compression without concrete mechanism. Preserve target token verification. Distinguish an enabling experiment from deployment."""
cfg=read('domains/spark/engine-config.json')
body=dict(model=cfg['model'],temperature=0,max_tokens=700,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=q+'\n'+json.dumps(data))])
write_json(r/'feedback-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:raw=json.load(resp)
write_json(r/'feedback-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert all(isinstance(v.get(k),str) for k in ('revise','next_probe','required_evidence','fivefold_status'))
write_json(r/'next.json',v)
