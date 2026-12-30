from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
data=json.loads(Path('runs/spark-code-043/replay/result.json').read_text())['cases']['train']['median_ms']
text=f"""Propose one exact CUDA L2 experiment in TensorFold prompt EXL3 MoE, two GB10s. Actual training verifier (ms): {data}. Exact-prefix cache had 0/162 hits. Every prompt row picks one shared expert and six routed. GPU has 24 MiB L2, maximum 18 MiB can persist. Shared per-projection trellis <=4 MiB; separate gate/up arrays fused in one kernel, down in its own. Each launch can hint only one contiguous address window. Propose per-launch cache policy for the shared gate and down weights, keep routing and math unchanged. State these residency hints cannot eliminate mandatory reads and how to test full throughput and outputs. Return JSON with mechanism, hypothesis, falsification."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=text)],temperature=0,max_tokens=900,chat_template_kwargs={'thinking':False})
write_json(r/'proposer-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,150) as f:resp=json.load(f)
write_json(r/'response.json',resp)
v=resp['choices'][0]['message']['content'].strip()
if v.startswith(chr(96)*3):v=v.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
write_json(r/'proposal.json',json.loads(v))
