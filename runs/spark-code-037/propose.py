from pathlib import Path
import json
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
result=read(r.with_name('spark-code-036')/'layout/train/result.json')
assert all(x['arms']['1']['ms']<x['arms']['0']['ms'] and x['arms']['1']['different']==x['arms']['1']['invalid']==0 for x in result['ranks'].values())
q="""Propose one deployable TensorFold engine source patch based on this training-only actual four-request prefill gate/up experiment. Choose the independently built stock-layout 64-column CUDA specialization with exact FP32 outputs on both ranks. The repacked version did not beat that control on both, and needs extra memory; training gate/up bytes alone are 65 GB per rank for all layers. Integrate the measured stock-layout kernel into the native SM121 fatbin; preserve installed kernel for other shape, architecture, and codebook, preserve normal decode, no weight copy at all. Use four paired complete service measurements and a fresh independent set, same positive gate. Name one falsifier. No achieved service speed claims. Return JSON strings change, eligibility, parity, falsifier."""
body=dict(model=cfg['model'],temperature=0,max_tokens=1200,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=q+'\n'+json.dumps(result))])
write_json(r/'input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:raw=json.load(resp)
write_json(r/'response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert all(isinstance(v.get(k),str) for k in ('change','eligibility','parity','falsifier'));write_json(r/'proposal.json',v)
