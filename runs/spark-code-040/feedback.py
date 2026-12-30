"""Ask the restored local model for a falsifiable engine experiment using only training evidence."""
import json
from pathlib import Path
from spark_rsi.bench import http_json, preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

root=Path(__file__).parent
def read(p):
    return json.loads(Path(p).read_text())

cfg=read('domains/spark/engine-config.json')
training=read(root/'development/results.json')['train']['035-vs-compact']
front=read(root/'prefix/frontier.json')['cases']['train']
trace=read('runs/spark-code-039/phases/analysis.json')['head']['train']
measure=read(root/'scan/result.json')['ranks']
info=dict(
    paired_training_goodput_gain_compact_argmax=training['mean_gain'],
    training_ms={s:trace[s]['elapsed'] for s in ('prefill','draft','verify')},
    original_full_batch_5x_budget_ms=front['budget_ms'],
    oracle_read_only_per_rank={rank:{key:(v['total_bytes'],v['median_ms']) for key,v in value['train'].items()} for rank,value in measure.items()},
    training_gold_lengths=front['lengths'],own_prompt_oracle_token_cap=front['own_prompt_token_prefix_cap'],
    oracle_training_bytes_by_prefill_prefix={k:v['total_bytes'] for k,v in front['uniform'].items()},
    decode_duplicate_second_expert_tile_fraction=.0338,
)
prompt="""Propose ONE new TensorFold engine-code diagnostic using ONLY the training evidence supplied. It must be practical on two GB10 ranks, four novel FIFO requests, no changes to expert weights and no cached answers. Target complete exact greedy outputs, including EOS, and an unmodified mixed/sampled path. Consider a causal independent prompt-only first draft (or another genuinely distinct way to reduce sequential target weight passes) before target prefill. The in-engine DSpark depends on target hidden taps; it cannot generate a free first block from the raw prompt today. A wrong draft may write KV, ring, Engram, sampler or DSpark state before being rejected. Give concrete ownership/truncation conditions including which state can be replayed. The goal is to identify a specific source-level experiment which can be falsified with only training cases before implementing a serving patch. If proposing a generator, specify a deterministic, implementable token-ID algorithm using only the current prompt; no oracle, task templates, access to gold/references, or unlisted auxiliary model. State what lower-cost independent draft can and cannot cover. Prior tests already cover second expert tiles, naïve lookahead copies, full-oracle one-pass target forward, larger DSpark blocks, dual streams, cross-rank argmax and prompt-only n-gram lookup. Do not repeat an oracle as a serving candidate, do not move target work across unresolved dependencies, and do not promise 5x. A new falsification probe on the rollback cost of rejecting an incorrect first block is also acceptable if tied to actual source state. Return JSON object with string fields mechanism, source_state, next_probe, falsify. Under 220 words."""
body=dict(model=cfg['model'],temperature=0,max_tokens=1700,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=prompt+'\n'+json.dumps(info))])
write_json(root/'next-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as reply:ans=json.load(reply)
write_json(root/'next-response.json',ans)
s=ans['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
proposal=json.loads(s)
assert all(isinstance(proposal.get(k),str) and proposal[k] for k in ('mechanism','source_state','next_probe','falsify'))
write_json(root/'next-proposal.json',proposal)
