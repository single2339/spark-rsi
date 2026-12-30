import json
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
base=read(r/'solo-002/screen/result.json')
first=read(r/'proposal.json')['first']
trial=read(r/f'CAP{first}'/'screen/result.json')
e={}
for l,d in [('base',base),('cap'+str(first),trial)]:
    e[l]=dict(scores=d['scores'],match=d['match'],counters={k:sum(x['speculative'][k] for x in d['rows']) for k in ['accepted','rounds','drafted']})
from collections import defaultdict
rows=read(r/'observations.json')
prior={};groups=defaultdict(lambda:defaultdict(float))
for x in rows:
    count=prior.get(x['name'],0);prior[x['name']]=x['accepted']
    if not x['shadow']:continue
    for threshold in (2,3,5):
        w=3 if threshold<=3 else 5
        prefix=0
        for a,b in zip(x['shadow'][str(w)]['ids'][:threshold],x['future']):
            if a!=b:break
            prefix+=1
        group=groups['after_2plus_accepted' if count>=2 else 'after_0_or_1']
        group['sum_correct_prefix_at_cap'+str(threshold)]+=prefix
    group['states']+=1
e['shadow_groups']=groups
cfg=read('domains/spark/engine-config.json')
msg=f"""As RSI proposer, use development results {e}. Choose the next GPU trial: CAP3 (bound before GPU at three, trained three-row pass, preserve confidence downstream), CAP5 (full trained five-row pass), or ADAPT (cap3 by default and cap5 after two or more drafts were just accepted, from previous verified path). First trial was CAP{first}. Pick a distinct candidate. Wrong oracles cannot be used live. Return JSON 'candidate', 'hypothesis', 'risk'. Aim to improve end-to-end single-stream generation and validate independent greedy outputs. No markdown."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=360,chat_template_kwargs={'thinking':False})
write_json(r/'feedback-input.json',body)
with pair_lock():
    bench.preflight(cfg)
    with bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:resp=json.load(f)
write_json(r/'feedback-response.json',resp)
d=json.loads(resp['choices'][0]['message']['content'].strip().strip(chr(96)).removeprefix('json').strip())
assert d['candidate'] in ('CAP3','CAP5','ADAPT') and d['candidate']!='CAP'+str(first)
write_json(r/'feedback.json',d);print(d,flush=True)
