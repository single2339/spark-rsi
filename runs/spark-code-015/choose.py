from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
obs=read('runs/spark-code-014/prefix-quality.json')
d={split:[[dict(off=x['emitted'],length=x['proposed'],available=x['comparable'],matched=x['correct_prefix']) for x in path] for path in tasks.values()] for split,tasks in obs.items()}
write_json(r/'proposer-input.json',d)
prompt='Choose the policy for a TensorFold Zig source patch. A request requesting more than 5 draft rows can fall back for several eligible passes. Only observe genuine verified neural windows with at least 6 granted positions. Count a miss if fewer than 6 drafts matched, reset on a successful sixth. After the chosen consecutive misses, clamp that request to 5 for the chosen number of attempts that would otherwise ask for >5, then probe full width. Target sampling, weights, outputs unchanged. Given the train and previously rejected validation traces, choose misses=1 or 2 and cooldown=2 or 3. No final test data. Return JSON with integer misses, cooldown and short hypothesis.'
cfg=read('domains/spark/engine-config.json')
with pair_lock():
 preflight(cfg)
 req=dict(model=cfg['model'],messages=[dict(role='system',content=prompt),dict(role='user',content=json.dumps(d))],max_tokens=320,temperature=0,chat_template_kwargs=dict(thinking=False))
 with http_json(cfg['endpoint']+'/v1/chat/completions',req,120) as f:res=json.load(f)
write_json(r/'response.json',res)
s=res['choices'][0]['message']['content'].strip()
if s.startswith('```'):s=s.split('\n',1)[1].rsplit('```',1)[0]
v=json.loads(s)
assert type(v['misses']) is int and v['misses'] in (1,2) and type(v['cooldown']) is int and v['cooldown'] in (2,3) and v['hypothesis']
write_json(r/'proposal.json',v);print(v)
