"""Feed only training results into the deployed model to nominate the next engine experiment."""
import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
early=read(r/'early/train/results.json')
ranks=read(r/'train/summary.json')['ranks']
goal=read(r/'window-budget.json')
root=Path('runs/spark-code-001/upstream/zig/src/families/dsv41')
native=(root/'draft.zig').read_text().splitlines()
evidence=dict(train_gain=read(r/'api/train/decision.json')['mean_gain'],projection_ms={n:v['0']['ms'] for n,v in ranks.items()},
    exit_quality={d:{k:v for k,v in score.items() if k!='streams'} for d,score in early.items()},
    cap_cost=[(v['horizon'],v['row_cap'],int(v['total_lower_bytes']/1e6)) for v in goal['cases'] if v['initial_prefix']==[0]*4],
    fivefold_budget_ms=goal['fivefold_ms'],measured_bandwidth_gbs={k:v['median_gb_s'] for k,v in read(r/'bandwidth.json').items()},
    backbone_prefill_ms=601,perfect_first98_additional_ms=120,perfect_first98_following_steps=[11,7],
    native_drafter_source='\n'.join(native[523:536]+native[581:603]+native[705:735]))
prompt=('Recommend one new source-level TensorFold experiment on the same 2x GB10 TP2 system. Target more than 5x goodput, same model, natural greedy responses and fixed four-client workload. '
'Use the training measurements below. cap_cost is an optimistic logical lower bound in megabytes per rank including prompt plus decode. '
'Early exit quality measures the existing final head on true causal prefixes after N of 40 layers, not speed. A known first draft is diagnostic only. '
'The deployed native neural drafter requires target taps. Do not assume a new trained checkpoint, cached answers, faster hardware, or access to future tokens. '
'Prior rounds already tested wider neural draft rounds, dynamic draft length, prompt suffix lookup, expert tiles, speculative oracle input and grouping wq_a. '
'A previous suggestion to skip target layers if a shallow prediction agrees with the final head is circular and rejected: observing agreement requires all 40 layers. The experiment must always verify every committed token with the full target. '
'Consider the native trained drafters Markov steps, which already compute vocabulary scores. Propose a diagnostic to test whether one alternate, globally second-ranked Markov token at a low-confidence divergence could recover enough full-target accepted tokens to justify extra verification rows. A second branch needs a continuation conditioned on the alternate; never reuse the wrong suffix as proof. Capture post-Markov scores on both TP shards, not pre-Markov dr.local scores or router top-k. Scope the first test to measuring gain before implementing tree cache writes. '
'Choose a distinct, testable mechanism that affects a large measured time component. Give a concrete early falsification experiment. Avoid inventing external libraries or pre-existing engine APIs. '
'Return concise JSON with keys mechanism, engine_stage, observable, failure_condition, limitation.\n'+json.dumps(evidence))
payload=dict(model=cfg['model'],messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=850,chat_template_kwargs=dict(thinking=False))
write_json(r/'next-input.json',payload)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as response:raw=json.load(response)
write_json(r/'next-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert all(v.get(k) for k in ['mechanism','engine_stage','observable','failure_condition','limitation'])
write_json(r/'next-proposal.json',v)
