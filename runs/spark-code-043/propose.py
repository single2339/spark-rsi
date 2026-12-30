import json,base64,struct
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
log=Path('runs/spark-code-041/identity/train/head.log')
events=[json.loads(s) for s in log.read_text().splitlines() if s.startswith('{"rsi_moe_layer"')]
assert events
k=events[0]['kind']
layers=[x for x in events if x['kind']==k and x['rsi_moe_layer']==39]
rows=[[a[0] for a in struct.iter_unpack('<i',base64.b64decode(x['pick']))] for x in layers]
assert len(rows)==4
data=dict(layer=39,rows=[len(a)//7 for a in rows],distinct_experts_full=len(set().union(*[set(a) for a in rows])),distinct_experts_last_rows=len(set().union(*[set(a[-7:]) for a in rows])))
(r/'training.json').write_text(json.dumps(data,indent=2))
text=("Propose one exact row-liveness optimization of TensorFold grouped prompt prefill based on this measured final layer. All KV state updates already finished before its FFN and DSpark taps taken at input to layers 37/38/39. Generation reads only the final FFN output row per prompt. Joint prefix verification needs all scored rows. Test final MoE with same prompt MMA/rows kernels and coefficient order while compacting input rows. Need preserve full DSpark absorb lengths and verify every consumed local FP32 word on both ranks, full logits where relevant. Give JSON keys mechanism, precondition, shadow_check, stop_condition in 100 words maximum. Data: "+json.dumps(data))
cfg=read('domains/spark/engine-config.json')
body=dict(model=cfg['model'],messages=[dict(role='user',content=text)],temperature=0,max_tokens=1200,chat_template_kwargs={'thinking':False})
(r/'proposer-input.json').write_text(json.dumps(body,indent=2))
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,150) as f:ans=json.load(f)
(r/'response.json').write_text(json.dumps(ans,indent=2))
v=ans['choices'][0]['message']['content'].strip()
if v.startswith(chr(96)*3):v=v.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
(r/'proposal.json').write_text(json.dumps(json.loads(v),indent=2))
