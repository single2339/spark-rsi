"""Record the RSI response to falsification from training-only measurements."""
from pathlib import Path
import json
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight,http_json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
prev=read(r.parent/'next-input.json')
summary=read(r/'train/result.json')
budget=read(r.parent/'cache-budget.json')
evidence={'training_probe':summary['ranks'],'original_budget_ms':budget['fivefold_ms'],
          'throughput_peak_gbs':budget['peak_gb_s'],
          'optimistic_mixed_ms':[(c['horizon'],c['row_cap'],round(c['ideal_mixed_128mib_physical_bytes_lower']/273e6,1)) for c in budget['cases'] if c['cuts']==[0]*4],
          'previous_proposal':read(r.parent/'next-proposal.json')}
prompt='''Review the failed rotated-input-zero hypothesis, using ONLY the training observations below. State whether it should advance. We require over 5x full-request goodput, same hardware, exact original model answers / target state, no response caching or bigger client batch. The reference memory bound covers existing compressed target weights in a synchronous 40-layer verifier, including a generous 128MiB per-rank cross-round cache and perfect draft guesses. Even if prompt/decode shared accesses are free, 9/20 horizon/row capacity costs 350.4ms in experts alone vs 348.6ms budget. Wider windows alone cannot remove the measured ~601ms prefill. Prior optimized SoTA attempts and latency budgets are in the preceding prompt. Do not propose repeated variants of zero skipping, confidence early-exit, compression by ordinary codecs, rank2 forks, long drafts alone, or preset cache warming. A different, genuinely viable premise is needed. If no concrete source-level idea changes the budget by a measured-enough amount, return no_supported_path. If advancing another idea, specify exactly which lower-bound assumption changes, why existing weights/semantics allow it, an independently checkable observation and the numeric break-even. No imaginary API or speculative claim of actual speedup. Return a JSON object with verdict, next_status (candidate or no_supported_path), reason, changed_assumption, required_observation.\n'''
payload={**prev,'messages':[prev['messages'][0],dict(role='assistant',content=json.dumps(evidence['previous_proposal'])),dict(role='user',content=prompt+json.dumps(evidence))]}
write_json(r/'feedback-input.json',payload)
cfg=read('domains/spark/engine-config.json')
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as f:response=json.load(f)
write_json(r/'feedback-response.json',response)
s=response['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert v['next_status'] in ('candidate','no_supported_path')
write_json(r/'feedback.json',v)
