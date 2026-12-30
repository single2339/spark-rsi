import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.evolve import write_json
from spark_rsi.engine_code import pair_lock
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json');e={}
for name in ('035','SMALL_BLOCK','SMALL_PADDED','COST_TABLE'):
    dest=r/name/'screen'
    if (dest/'result.json').exists():
        d=read(dest/'result.json');e[name]=dict(scores=d['scores'],exact=d['match'],rounds=sum(x['speculative']['rounds'] for x in d['rows']))
    elif (dest/'failure.json').exists():e[name]=read(dest/'failure.json').get('error','missing kernel')
    else:e[name]='warmup failed with MissingTritonVariant'
prompt=f"""RSI round 2: only the training HTTP observations are {e}. Review your previous selection. Goal is a genuine 2x single stream increase. Return JSON next, hypothesis, stop with next either TARGET_GRAPH (test single-stream target CUDA graph while keeping the eager drafter, its exact widths and probabilities; previous graphs=1 changed both target and drafter) or CONFIRM (freeze strongest measured training candidate immediately). Repeated greedy free-draft diagnostics are not production results. If the main bottleneck is unchanged, identify what would need to change for 2x. No validation labels have been used."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=400,chat_template_kwargs={'thinking':False})
write_json(r/'feedback-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:resp=json.load(f)
write_json(r/'feedback-response.json',resp)
v=resp['choices'][0]['message']['content'].strip().strip(chr(96))
if v.startswith('json'):v=v[4:].strip()
d=json.loads(v);assert d['next'] in ('TARGET_GRAPH','CONFIRM')
write_json(r/'feedback.json',d)
print(d,flush=True)
