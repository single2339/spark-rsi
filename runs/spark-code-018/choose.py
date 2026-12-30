import json
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import http_json,preflight
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
d=read(r/'route/summary.json')
cfg=read('domains/spark/engine-config.json')
prompt=('Propose the CUDA scheduling change for the TensorFold gate/up kernel on a pair of GB10s. Actual training route statistics across 40 layers follow. '
'bytes and live_tiles arrays are [unique expert,16-row tile,32-row tile]. grid16 and grid32 are total worklist bounds before column and matrix factors. '
'Current fast 16-row kernel launches four blocks per 64-row work item. Reuse the existing 32-row GPU work list, launch one block per item, specialize at runtime on whether a 17th row exists. Sparse items run 16-row math, dense items run 32-row math with each weight load reused across both groups. '
'Compare one mixed launch with two launches split into sparse/dense, allowing a different shared memory reservation for each. The baseline 16-row kernel uses 3 stages and 128 threads. '
'Choose candidate stage count (2 or 3) for compact variants to balance shared memory, prefetch, and occupancy. Keep exact FP32 summation order. Return JSON with integer stages and hypothesis. Do not claim a measured speedup.')
with pair_lock():
 preflight(cfg)
 payload=dict(model=cfg['model'],messages=[dict(role='user',content=prompt+'\n'+json.dumps(d))],temperature=0,max_tokens=260,chat_template_kwargs=dict(thinking=False))
 write_json(r/'proposer-input.json',payload)
 with http_json(cfg['endpoint']+'/v1/chat/completions',payload,120) as res:raw=json.load(res)
write_json(r/'response.json',raw);s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert type(v['stages']) is int and v['stages'] in (2,3) and v['hypothesis']
write_json(r/'proposal.json',v)
