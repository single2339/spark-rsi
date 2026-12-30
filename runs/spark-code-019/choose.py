import json
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import http_json,preflight
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
d=read('runs/spark-code-018/occupancy.json')
cfg=read('domains/spark/engine-config.json')
prompt=('On the TensorFold GB10 training replay, the gate/up mixed 16/32-row CUDA block took 191.81 and 189.58 ms total on the two TP ranks. Fixed16 took 189.50 and 190.49. Mixed uses 197 registers/thread and at most two resident blocks, fixed16 uses 123 and three. Choose a stage count (integer 2 or 3) for a narrower mixed block, 64 columns instead of 128, half as many result accumulators and twice the column grid. Choose minimum blocks/SM (integer 3 or 4) for a separate compiler launch-bounds experiment retaining 128 columns. Each block has 128 threads. Return JSON with stages, min_blocks, hypothesis. Preserve per-output arithmetic. No observed performance claims.')
with pair_lock():
 preflight(cfg)
 payload=dict(model=cfg['model'],messages=[dict(role='user',content=prompt+'\n'+json.dumps(d))],temperature=0,max_tokens=260,chat_template_kwargs=dict(thinking=False))
 write_json(r/'proposer-input.json',payload)
 with http_json(cfg['endpoint']+'/v1/chat/completions',payload,120) as res:raw=json.load(res)
write_json(r/'response.json',raw);s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert type(v['stages']) is int and v['stages'] in (2,3) and type(v['min_blocks']) is int and v['min_blocks'] in (3,4) and v['hypothesis']
write_json(r/'proposal.json',v)
