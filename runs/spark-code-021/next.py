"""Ask the local model for a single falsifiable experiment using training evidence only."""
from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
c=read('domains/spark/engine-config.json')
source=Path('runs/spark-code-001/upstream/zig/src/families/dsv41')
budget=read(r/'cache-budget.json')
evidence=dict(actual_native_forks=read(r/'verified/train/result.json'),budget_ms=budget['fivefold_ms'],
    expert_weight_ms_at_273GBs_128MiB_cache=[(x['horizon'],x['row_cap'],round(x['cache'][str(128*2**20)]['ms_at_273_gbs'],2)) for x in budget['cases'] if x['cuts']==[0]*4],
    ordinary_prompt_backbone_ms=601,independent_of_decode=True,prompt_tokens=414,output_tokens=156,
    measured_contiguous_GBs=[245.0,248.0],prefill_logical_expert_GB_per_rank=49.40,
    greedy_complete_40_layers_required=True,
    source_expert=(source/'exl3_experts.zig').read_text().splitlines()[235:267])
text='''You select the next source-level TensorFold optimization experiment. One TP2 model on two GB10, four FIFO requests. Need >5x end-to-end goodput vs deployed binary, identical entire greedy answers, same model and cache protocol. Treat speedup as an open hypothesis. Given the bounded time, identify ONE concrete measurement or patch aimed at altering the actual amount of target weight traffic or prefill work. Pick something not already tried. A speculative improvement alone cannot shrink 601ms of prompt time. If its optimistic timing cannot reach 5x alone, state precisely what additional condition is required. Reject any approach that uses the expected answer, alters authoritative logits/KV state, silently changes the workload, or advertises simulated speedups as measured. Previously tried: prompt batching, coalescing, packed Q and W projections, expert tiles / CTA worklists, register adjustments, longer native drafts, suffix lookup, untrained early exit, full-target oracle fusion, post-Markov alternate. Compressed expert bytes tested high entropy. Test if there is a concrete opportunity for exact work elimination using the actual routed expert input representation, or propose a higher-leverage approach if more promising. No presumed external trained weights, hardware upgrades or disk cache wins. Name exact input tensors, proof of equivalence and a cheap falsifier; account for Hadamard rotation and sharing compressed weights across rows if looking at sparse activations. No output should claim 5x has been proven. Return JSON with keys mechanism, source_location, measurement, success_condition, falsifier, fivefold_dependency.\n'''
payload=dict(model=c['model'],messages=[dict(role='user',content=text+json.dumps(evidence))],temperature=0,max_tokens=1100,chat_template_kwargs={'thinking':False})
write_json(r/'next-input.json',payload)
with pair_lock():
    preflight(c)
    with http_json(c['endpoint']+'/v1/chat/completions',payload,180) as f:raw=json.load(f)
write_json(r/'next-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
out=json.loads(s)
assert all(out.get(k) for k in ('mechanism','source_location','measurement','success_condition','falsifier','fivefold_dependency'))
write_json(r/'next-proposal.json',out)
