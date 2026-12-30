import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
evidence=json.loads((r/'oracle/results.json').read_text())
prompt=f"""You are the RSI proposer for real TensorFold 035 on 2x GB10. One greedy active Chinese prose stream. Development rate 54.44 t/s, 1.845 tokens per round. The perfect free draft diagnostic measured {evidence}. Fixed K4 slowed production to 49.01. Graphs gave inconsistent gains. The trained DSpark block is five, dr.n extended to eight for larger requests, 035 uses five for requested depth <=5 even for a single stream. Another way to improve the useful tokens per millisecond is to change the number of mask positions used in the DSpark transformer, preserving all requested predictions and applying normal target verification. Forced wide verification already failed. Choose a first reversible source edit from SMALL_BLOCK (run three positions for a single eager stream when steps<=3, keep 5/8 otherwise), FULL_BLOCK (use eight even for one shallow eager stream), or COST_TABLE (use the newly measured verification times for width 3,5,9). Choose and rank two of these variants as fallback if the first loses. Give expected tradeoffs, exact quality check, a single falsifiable hypothesis. No data from independent tests is provided. Return a JSON object with 'first' and 'second' (exact uppercase option names), 'hypothesis', and 'quality'. No markdown."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=540,chat_template_kwargs={'thinking':False})
write_json(r/'proposer-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f: response=json.load(f)
write_json(r/'proposer-response.json',response)
v=response['choices'][0]['message']['content'].strip().strip(chr(96))
if v.startswith('json'):v=v[4:].strip()
choice=json.loads(v)
assert len({choice['first'],choice['second']})==2 and {choice['first'],choice['second']}<={'SMALL_BLOCK','FULL_BLOCK','COST_TABLE'}
write_json(r/'proposal.json',choice)
print(choice)
