from pathlib import Path
import json
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
s=Path('runs/spark-code-013/upstream.cuh').read_text()
line=s[s.index('    const size_t kstride',s.index('void mma_slice')):s.index('    const int rg =',s.index('void mma_slice'))]
q="""Return brief JSON strings layout, loader, falsification, service. Propose a reversible TensorFold GPU experiment in the native 64-column gate/up MMA. The stock packed EXL3 buffer has [Ktile][Ntile][trellis word] order. Group the four neighbouring 16-column tiles consumed by one native CTA and make all their K tiles contiguous, preserving every compressed word and the original ordered accumulation; compare a recompiled unchanged addressing control, changed addressing and shipped kernel. Give exact address maps and note pack time, memory, all output bits, service decode compatibility. Main endpoint is original-normalized FIFO-four quality/SLO goodput. Only training data follow; do not invent improvements.\n"""
data=dict(source=line,gate_up_ms=258.44,attention_ms=read(r/'attention/train/attention.json')['head'],fivefold_budget_ms=355.63)
body=dict(model=cfg['model'],temperature=0,max_tokens=1400,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=q+json.dumps(data))])
write_json(r/'proposer-input.json',body)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:raw=json.load(resp)
write_json(r/'proposer-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert all(isinstance(v.get(k),str) for k in ('layout','loader','falsification','service'))
write_json(r/'proposal.json',v)
