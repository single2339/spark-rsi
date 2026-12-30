"""Choose a cross-stream prefill experiment from training evidence only."""
from pathlib import Path
import json
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
p=Path('runs/spark-code-001/upstream/zig/src/families/dsv41/prompt.zig').read_text().splitlines()
training=read(r/'measure/summary.json')['nodes']
stats={role:{a:round(v['ms'],2) for a,v in arms.items()} for role,arms in training.items()}
prompt=('Choose one source-level experiment for the next TensorFold GB10 TP2 target-prefill iteration. '
        'In training, exact compact gate/up variants could not beat fixed16 on both ranks: '+json.dumps(stats)+'. '
        'A separate diagnostic on four training prompts with 414 rows needs 601 ms just for the target backbone; full service fivefold budget for these inputs is 349 ms. '
        'Grouped prefill already packs routed expert rows, but loops over streams for attention. The current implementation shares several scratch buffers between streams. '
        'Consider either hoisting repeated weight preparation for long per-stream prompt GEMMs or packing the same dense projection across streams. '
        'The previous suggestion to call grouped() on wo_a for all rows violates its 128-row buffer contract and the within-stream wo_a option was already measured in 017. Exclude wo_a. Restrict the candidate to packing wo_b shared weights across streams, or another single projection named wq_a, wq_b or wkv. Do not assume distinct matrices have identical weights. '
        'Pick exactly one projection and one change supported by the code below. If scratch is shared, account for lifetimes, strides and ring positions. '
        'Provide a measurable first experiment that separates the projection, packing and synchronization costs; baseline replay must compare output on both ranks. '
        'Do not use known future answers in the proposal, invent throughput or change the checkpoint. Be concise (under 180 words). Respond with JSON containing projection, change, measurement, rejection.\n'
        + '\n'.join(p[720:780]+p[850:880]))
payload=dict(model=cfg['model'],messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=1100,chat_template_kwargs=dict(thinking=False))
write_json(r/'next-input.json',payload)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',payload,120) as response:
        raw=json.load(response)
write_json(r/'next-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s)
assert all(v.get(k) for k in ['projection','change','measurement','rejection'])
write_json(r/'next-proposal.json',v)
