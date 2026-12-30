"""Train-only proposal after the service and verified long-window measurements."""
import json
from pathlib import Path
from spark_rsi.bench import http_json, preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

r = Path(__file__).parent
def read(p):
    return json.loads(p.read_text())
w = read(r/'wide/train/result.json')
floor = read(r/'traffic-floor.json')
t = read(r/'api/train/decision.json')
data = dict(training_budget_ms=floor['goal_ms'], floor=floor['cases'], oracle_target_ms=w['means'],
            oracle_target_widths=w['widths'][:2], prefetch_service_training=t['mean_gain'],
            training_prompt_tokens=414, prefill_prefix=read(r/'fused-first.json')['first_cap_not_ruled_out_any_prefix'],
            old_causal_prefix_trials=read(r.with_name('spark-code-019')/'prefix/tail-results.json'),
            prior_prompt_input_projection="Round 020 grouped wq_a and wkv for short rows bit-exact but slower at 15.41 vs 15.13 ms on the head; two all-row alternatives changed bits.", prior_output_projection="Round 017 tried independent tiled wo_a, and 026 decode wo_b. Avoid simply repeating these.", target_layers=40, native_drafter_taps=[37,38,39],
            prompt_copy_bound_ms=read(r/'lookup.json')['cases']['8']['lower_ms_for_any_shorter_prefix'],
            earlier_warm_prefill_ms=667, earlier_warm_prefill_expert_ms=342,
            sampled_weight_bytes_per_rank=1695608832, equal_32_or_128_byte_tiles_same_offsets=0)
q="""Give one falsifiable next TensorFold source experiment for two GB10 ranks. Goal: fivefold complete native FIFO-four fixed-model throughput, exact greedy tokens, natural EOS, zero answer caches or teacher at service time. Data are training only. Ideal free long proposals have been timed on the real target; target-only latency can exceed the whole budget. Do not claim an unmeasured speedup. Avoid testing a longer draft alone, changing client concurrency, small prefetch tweaks, installing unrelated weights, or another generic kernel rewrite. Consider a specific change to the grouped target prompt itself, for example reducing repeated target weight reads across distinct per-request attention calls while retaining each request's causal state. Account for existing grouped routed experts, lowering an elapsed bound vs observing speedup, and prioritize a small reversible diagnostic. Return one JSON object with short English strings: mechanism, required_change, first_measurement, rejection, feasible_5x. If evidence cannot support fivefold, say so. Do not invent measurements."""
cfg=read(Path('domains/spark/engine-config.json'))
body=dict(model=cfg['model'],temperature=0,max_tokens=850,chat_template_kwargs={'thinking':False},
          messages=[dict(role='user',content=q+'\n'+json.dumps(data))])
write_json(r/'next-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:
        raw=json.load(resp)
write_json(r/'next-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith('```'):
    s=s.split('\n',1)[1].rsplit('```',1)[0]
v=json.loads(s)
assert all(isinstance(v.get(k),str) for k in ('mechanism','required_change','first_measurement','rejection','feasible_5x'))
write_json(r/'next.json',v)
