import json
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight,http_json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
src=Path('runs/spark-code-024/parent-src/zig/src/families/dsv41')
m=(src/'model.zig').read_text().split('    pub fn fillGroup(')[1].split('    /// The prompt')[0]
p=(src/'prompt.zig').read_text().split('pub fn head(')[1].split('pub fn endLayer')[0]
query="""The training phase trace reports MoE experts as the largest grouped prefill stage (342ms/rank). Choose a source patch to eliminate unnecessary final-layer expert work in TensorFold fillGroup. The classifier only consumes the last resulting row of each input. All positions still require all target KV and DSpark taps. Current exact grouped experts.prompt() accepts at least 64 rows and padding may repeat initialized numerical rows. Return JSON containing hypothesis, compact_when, row_indices, pad_strategy, keep_full, gather_layout and head_view. Use under 300 words total. Gather only one initialized FP32 row per request and offset the head view. Specify exact equations and how to handle small and mixed groups. No changes to output length, computations on retained rows, or cache layout. Source follows.\n"""
payload=dict(model=cfg['model'],temperature=0,max_tokens=1250,chat_template_kwargs=dict(thinking=False),messages=[dict(role='user',content=query+m+p)])
write_json(r/'proposer-input.json',payload)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as h:raw=json.load(h)
write_json(r/'response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
write_json(r/'proposal.json',json.loads(s))
