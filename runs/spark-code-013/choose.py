from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
raw=read('runs/spark-code-009/replay/profile.json')
tables={role:[sum(row['bins'][i] for row in rows if 'prefill_access' in row) for i in range(5)] for role,rows in raw.items()}
assert tables['head']==tables['worker']
d={'experts_by_routed_rows_1_4_5_8_9_16_17_32_over32':tables,'prior_sparse_gate':read('runs/spark-code-009/api/train/decision.json'),
   'prior_kb2_gate':read('runs/spark-code-007/api/train/decision.json'),'head_dim':5120,'intermediate_per_rank':1152}
write_json(r/'proposer-input.json',d)
prompt='Propose a CUDA TensorFold source edit for the largest prefill phase, the EXL3 gate/up projection. Adopt the upstream M2 cooperative weight loader and preserve the original FP32 chain and split sums exactly. We compare 16 and 32 active member rows per block, 4 warps and 128 columns, against the existing 64-row kernel on two GB10. Choose stages 2, 3 or 4 for the cp.async pipeline. Return only JSON with integer stages and a short hypothesis. Diagnostic, not a performance claim.'
with pair_lock():
    preflight(cfg)
    req=dict(model=cfg['model'],messages=[dict(role='system',content=prompt),dict(role='user',content=json.dumps(d))],max_tokens=300,temperature=0,chat_template_kwargs=dict(thinking=False))
    with http_json(cfg['endpoint']+'/v1/chat/completions',req,120) as f:res=json.load(f)
write_json(r/'response.json',res)
v=res['choices'][0]['message']['content'].strip()
if v.startswith('```'):v=v.split('\n',1)[1].rsplit('```',1)[0]
v=json.loads(v)
assert type(v['stages']) is int and v['stages'] in (2,3,4) and isinstance(v['hypothesis'],str)
write_json(r/'proposal.json',v)
print(v)
