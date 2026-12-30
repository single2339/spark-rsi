from pathlib import Path
import json
from spark_rsi.bench import http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
p=Path(__file__).parent
def read(f): return json.loads(Path(f).read_text())
cfg=read('domains/spark/engine-config.json')
evidence={'bound':{r:v['max_saved_fraction'] for r,v in read(p/'cache-bound.json').items()},
          'warm_over_swept':{r:v['warm_over_swept'] for r,v in read(p/'replay/summary.json').items()},
          'width8_with_16_rows':read('runs/spark-code-010/api/train/decision.json'),
          'native5_with_24_rows':read('runs/spark-code-006/api-24/train/decision.json'),
          'logical_GB_by_cap':{c:read(f'runs/spark-code-006/routes-{c}/summary.json')['head']['separate']/1e9 for c in (16,24)}}
write_json(p/'proposer-input.json',evidence)
system='Choose the next source-backed TensorFold TP2 experiment. Frozen checkpoint, four FIFO clients, complete natural answers, exact token and cache gates. Study the interaction of the already compiled demand-adaptive 5/8-position source patch with a wider shared target verifier. Choose a cap, 20 or 24 rows, for the next build (16 already measured). The existing larger-window source patch splits unsupported routing projections. Optimize full-burst goodput. Reduced re-reads across rounds can matter even if retaining bytes in L2 across rounds cannot. Interpret lower total request rounds cautiously. No request IDs, hidden tests or workload-specific shortcuts. Return JSON with integer round_rows and a short falsifiable hypothesis.'
with pair_lock(),http_json(cfg['endpoint']+'/v1/chat/completions',dict(model=cfg['model'],messages=[dict(role='user',content=system+'\n'+json.dumps(evidence))],temperature=0,max_tokens=360,chat_template_kwargs={'thinking':False}),90) as resp:
    raw=json.load(resp)
write_json(p/'proposer-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith('```'):s=s.split('\n',1)[1].rsplit('```',1)[0]
obj=json.loads(s)
assert type(obj['round_rows']) is int and obj['round_rows'] in (20,24) and isinstance(obj['hypothesis'],str) and 0<len(obj['hypothesis'])<3000
write_json(p/'proposal.json',obj)
print(obj)
