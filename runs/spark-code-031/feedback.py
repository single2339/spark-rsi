"""Use training measurements and exact-weight samples to select a new engine hypothesis."""
from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p: json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
trace=read(r/'trace-result.json')['train']
evidence={'training_A_B':read(r/'api/train/decision.json'),
          'training_trace':{k:{f:trace[k][f] for f in ('rounds','held_tokens','verified_drafts','accepted')} for k in ('parent','candidate')},
          'physical_model':read(r/'horizon.json'),
          'weights':read(r/'trellis.json')}
q="""Propose the next TensorFold source experiment for the two DGX Sparks sharing the original model TP=2. Read only the attached training observations. Need five times four-FIFO complete-request goodput (349 ms); any positive causal increment after all quality and independent gates may be retained. Native compressed EXL3 expert reads dominate decode, warm prompt alone takes ~660ms, and the table bounds separate exact prompt and decode with a perfect draft. Check whether the observed page codecs save enough to justify a GPU decoder. Do not extrapolate a general entropy theorem from the page sample. Consider a genuinely different exact mechanism that changes the bound's premises or a measured incremental opportunity, e.g., if reducing weights by lossless packing is unsupported, ask whether real activation tiles are exactly zero on all active rows of an expert, and whether the down transform keeps zeros. Source uses expert FWHT; reason about actual post-transform input to the packed matrix. Prior work rejected stale rows, whole-prefix lookups, extended EOS and oracle first-draft prefill alone as fivefold solutions. Specify source site and an inexpensive falsifier using a training input, include which numerics must match. No reuse of known answers, no changed precision, no new hardware or smaller model. If mechanisms cannot plausibly hit fivefold alone, say that. Return only JSON with four short English string fields mechanism, source, falsifier, scope."""
body=dict(model=cfg['model'],temperature=0,max_tokens=1400,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=q+'\n'+json.dumps(evidence))])
write_json(r/'next-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp:
        raw=json.load(resp)
write_json(r/'next-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
out=json.loads(s)
assert all(isinstance(out.get(k),str) and out[k] for k in ('mechanism','source','falsifier','scope'))
write_json(r/'next.json',out)
