from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.evolve import write_json
from spark_rsi.engine_code import pair_lock
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
d=read(r/'train-score.json')
s=(Path('runs/spark-code-024/parent-src')/'zig/src/families/dsv41/lanes.zig').read_text()
query="""Act as RSI's TensorFold Zig code proposer. An audited native trace of the current 20-row verifier shows some neural draft chain rows FOLLOW the request's own stopping token. Such rows can never contribute to a natural answer. Longer alternatives built from target argmax edges saw only a few matches on these same training starts. For this trial implement the short, causal EOS truncation. Preserve the EOS row itself so the original target still verifies it and its own output. Do not examine answers or change client sampling. At the end of askDrafts the core installs s.next.count=r.depth, then if the optional callback backend.vtable.tree returns a Held it uses that count. windows.plan reads its count when tokens and parents are null. The TensorFold backend holds plain host token IDs in lane.held[0..lane.nheld]. Use the intact prior behavior (return null) when no shortening is indicated, when a stream has a gate or a non-greedy sampler, or while forced tokens are queued. Never mutate the stream, stored draft, weights or KV. Implement ONLY the body of this existing callback signature, inserted as a new method on Lanes:
fn stopBoundedDraft(ptr: *anyopaque, s: *lanes.Stream, _: std.mem.Allocator) anyerror!?lanes.stream.Held
Use of(ptr).streams.getPtr(s) orelse return error.UnknownStream. Use s.isEos(token), not a hard-coded ID. s.gate is optional, s.force.items is a slice and s.sampling is optional whose value has .temperature. Held.count is u32. No allocations, debug prints or diagnostics. The harness separately instruments both target rank inputs. Return a JSON object {hypothesis,body} where body is Zig statements only, no function braces. State the local direction without claiming 5x."""
cfg=read('domains/spark/engine-config.json')
payload=dict(model=cfg['model'],temperature=0,max_tokens=900,chat_template_kwargs=dict(thinking=False),messages=[dict(role='user',content=query+'\n'+json.dumps({k:{a:b for a,b in v.items() if a!='details'} for k,v in d.items()})+'\n'+s[s.index('    fn probabilitiesFn'):s.index('    /// Whether a kept state')])])
write_json(r/'proposer-input.json',payload)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as res:raw=json.load(res)
write_json(r/'response.json',raw)
txt=raw['choices'][0]['message']['content'].strip()
if txt.startswith(chr(96)*3):txt=txt.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
obj=json.loads(txt);write_json(r/'proposal.json',obj);print(obj['body'])
