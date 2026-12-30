from pathlib import Path
import json
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight,http_json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
d=json.loads((r/'results.json').read_text())
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
summary=[{k:v['ms'] for k,v in run.items()} for run in d['replays']]
source=Path('runs/spark-code-001/upstream/zig/src/families/dsv41/prompt.zig').read_text()
excerpt=source[source.index('    // wo_a:'):source.index('/// kv_source_update')]
prompt=('Choose one real Zig source edit to benchmark in the measured TP2 prefill attention output projection. '
'For long groups the current GEMM unpacks the whole EXL3 weight into scratch before each output projection. '
'The existing compressed grouped linear supports 1..128 rows and combines all wo_a groups in one launch. '
'For TP2, hidden 5120, 128 < n <= 512, test slicing the row dimension into groups without unpacking weights, '
'reusing existing grouped calls and preserving row strides, column boundaries, weights, and FP32 wo_b. '
'Choose scope "both" (group wo_a and wo_b) or "wo_a" (only group wo_a, keep original wo_b), '
'and slice_rows 64 or 128. Smaller slices reduce scratch pressure but reread weights more often. '
'The frozen production parent is code008. Ordinary API results will determine acceptance, independent tests hidden. '
'Return JSON with scope, slice_rows, hypothesis.')
with pair_lock():
 preflight(cfg)
 payload=dict(model=cfg['model'],messages=[dict(role='user',content=prompt+'\n'+json.dumps(dict(phases_ms=summary,source=excerpt)))],temperature=0,max_tokens=280,chat_template_kwargs=dict(thinking=False))
 write_json(r/'proposer-input.json',payload)
 with http_json(cfg['endpoint']+'/v1/chat/completions',payload,120) as res:raw=json.load(res)
write_json(r/'response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith('' + chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s);assert v['scope'] in ('wo_a','both') and type(v['slice_rows']) is int and v['slice_rows'] in (64,128)
write_json(r/'proposal.json',v)
