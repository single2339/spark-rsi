from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
train=json.loads((r/'prefix.json').read_text())['train']
text=f"""We are optimizing real TensorFold TP2 engine code, fixed four FIFO requests. The training batch has {train['reusable_rows']} reusable exact prefix rows among {train['input_rows']} and zero full 8-token blocks, so cross-request prefix caching alone has little coverage. Parent source fillGroup allocates each request's BF16 FFN x, int32 picks, float weights and FP32 partial outputs separately. Its grouped promptBatch uses 4 GPU copies per request per layer to pack the first three and scatter the output; hidden=5120, slots=7. Propose a falsifiable source change using consecutive row slices in four combined device buffers, with original kernels, rank order, per-request state and natural EOS. Indicate how to handle holes if the model cuts old positions at mid-depth, how to do a byte-identical output shadow, and why it may fail to help. Return JSON fields mechanism, fallback, test, limitation; do not assert a speedup."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=text)],temperature=0,max_tokens=900,chat_template_kwargs={'thinking':False})
write_json(r/'proposer-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,150) as f:resp=json.load(f)
write_json(r/'response.json',resp)
v=resp['choices'][0]['message']['content'].strip()
if v.startswith(chr(96)*3):v=v.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
write_json(r/'proposal.json',json.loads(v))
