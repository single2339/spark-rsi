"""Request a bounded row-gather change from the local RSI proposer using training evidence."""
from pathlib import Path
import json
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
counts={h:v['train'] for h,v in read('runs/spark-code-029/engram-rows.json').items()}
src=Path('runs/spark-code-024/parent-src/zig/src/families/dsv41/prompt.zig').read_text()
snippet=src[src.index('fn aioGather('):src.index('/// The decoder',src.index('fn aioGather('))]
query="""Propose a TensorFold engine patch to reduce actual NVMe Engram lookups during grouped prefill. Exactly one candidate. Local profile: 27-31 ms for row preparation per four requests on head, single rank. Expert gate/up scale identity checked: zero equal vectors or 128-wide blocks. A fivefold training budget is 349 ms; this patch can only contribute part. Immutable Engram table; existing promptGather returns both FP8 bytes and scales in row order; AIO failures must propagate; each caller owns its buffers. Request IDs are arbitrary and repeats can be nonadjacent. Return JSON fields hypothesis, algorithm, correctness, failure_path, falsifier. Consider first-appearance compaction by row ID within a call, gather directly into the output prefix, then expand backward via inverse indices; never alias memcpy on identical source and destination. Include a cheap fallback for short inputs; do not use cross-request cache. Measurement includes compaction, allocations, and expansion. Specify exact comparison baseline at microbenchmark and service. No commands. Use 70 words per field max."""
body=dict(model=cfg['model'],temperature=0,max_tokens=850,chat_template_kwargs=dict(thinking=False),messages=[dict(role='user',content=query+'\n'+json.dumps(counts)+'\n'+snippet)])
write_json(r/'proposer-input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,150) as resp:raw=json.load(resp)
write_json(r/'response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
proposal=json.loads(s);assert set(('hypothesis','algorithm','correctness','failure_path','falsifier'))<=proposal.keys()
write_json(r/'proposal.json',proposal)
