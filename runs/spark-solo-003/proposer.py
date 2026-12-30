import json
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
obs=read(r/'observations.json')
from collections import Counter
stats={}; requested=Counter()
for x in obs:
    if x['shadow']:
        requested[x['shadow']['3']['steps']]+=1
for w in (3,5,8):
    xs=[x for x in obs if x['shadow']]
    stats[w]={}
    for k in range(1,w+1):
        xs2=[x for x in xs if len(x['future'])>=k]
        stats[w][k]=sum(x['future'][:k]==x['shadow'][str(w)]['ids'][:k] for x in xs2)
e=dict(measured=read(r/'diagnosis.json'),requested=requested,correct_prefixes_by_width=stats)
write_json(r/'training-evidence.json',e)
msg=f"""You are the RSI proposer optimizing single active Chinese prose generation on two GB10s, live solo-002. Evidence: {e}. widths 3,5,8 were shadow-evaluated on identical real decode states; values are offline matches, not speed. 002 shrinks the device block only when already asked for <=3 steps; current lane scheduler almost always asks for eight and then throws away most scores before verification. Select two next trials from integers 2,3,5: cap the requested neural draft depth BEFORE its GPU pass only for sole active stream; keep the existing post-draft confidence allocator, exact target verification, other paths. Cap 2 uses a 3-row GPU block. Each removed Markov step eliminates one two-rank collective. Rank by expected service speed; give one falsifiable reason and a risk. JSON keys first (integer), second (integer), rationale, risk. No markdown."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=450,chat_template_kwargs={'thinking':False})
write_json(r/'proposal-input.json',body)
with pair_lock():
    bench.preflight(cfg)
    with bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:resp=json.load(f)
write_json(r/'proposal-response.json',resp)
s=resp['choices'][0]['message']['content'].strip().strip(chr(96)).removeprefix('json').strip()
d=json.loads(s)
assert d['first']!=d['second'] and {d['first'],d['second']}<={2,3,5}
write_json(r/'proposal.json',d);print(d,flush=True)
