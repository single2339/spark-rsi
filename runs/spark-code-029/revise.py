from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.evolve import write_json
from spark_rsi.engine_code import pair_lock
r=Path(__file__).parent;cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
# The bypass is known from the model's general addStream source. No held-out test is sent to the proposer.
q="""Revise your TensorFold patch after source review. core/lanes/engine.zig addStream initializes the first held chain directly from requested depth, bypassing the optional .tree callback used later. The shared windows.plan reads p.held=q.count for every opaque held chain. Infrastructure will add a dedicated optional backend callback which is invoked only when q.parents and s.lanes are null and called with q.count. All request/copy/forced/explicit tree paths preserve their prior behavior. Generate only the body of fn stopBoundedDraft(ptr:*anyopaque, s:*lanes.Stream, requested:u32) u32. Previously measured 6 post-EOS target rows among 163 native training rows. Goal: for greedy ungated streams without queued forced tokens, preserve the EOS input row and its target check; omit only held rows following the first token where s.isEos(tok). Return requested when missing state, normal inputs, insufficient held length, or unsupported; do not hide an invalid held count. l.held is a fixed u32 array, l.nheld is usize; use of(ptr).streams.getPtr(s). Do not allocate, mutate, print, call a model, or return an optional. Keep it short. Return JSON {hypothesis,body} only. Do not state an unmeasured service multiple."""
q+="\nYour rejected proposal used nonexistent st.forced_count, st.gated, st.greedy, and st.l. Here is valid field usage from the compiler-tested earlier callback. Adapt its fallback from null to requested, use l.held[0..requested] only after checking requested<=l.nheld. Return @intCast(i+1) directly at the first EOS and requested at the end. Return statements only in body, no signature.\n"+json.loads((r/'revision-1/proposal.json').read_text())['body']
pay=dict(model=cfg['model'],temperature=0,max_tokens=750,chat_template_kwargs=dict(thinking=False),messages=[dict(role='user',content=q)])
write_json(r/'proposer-input.json',pay)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',pay,180) as res:raw=json.load(res)
write_json(r/'response.json',raw);s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
obj=json.loads(s);write_json(r/'proposal.json',obj);print(obj['body'])
