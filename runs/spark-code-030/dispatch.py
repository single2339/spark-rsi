"""Join measured train arms to their actual prefill grouping without changing the promotion gate."""
import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
out=r/'api'
def lines(n):return list(map(json.loads,(out/n).read_text().splitlines()))
groups=lines('dispatch.jsonl');bins=lines('kernel-dispatch.jsonl')
assert len(groups)==len(bins)
tasks=[t['id'] for t in read(r/'workloads.json')['train']]
candidate=read(r/'build/builds.json')['candidate']['head'];a={'parent':[],'candidate':[]}
for group,binary in zip(groups,bins):
    assert group['ids']==binary['tasks'] and group['groups']['head']==group['groups']['worker']
    if group['ids']!=tasks: continue
    side='candidate' if binary['ranks']['head'][0].split()[0]==candidate else 'parent'
    rep=len(a[side]);record=read(out/'train'/f"{rep}-{'candidate' if side=='candidate' else 'baseline'}.json")
    sizes=[x['group_prefill'] for x in group['groups']['head']]
    assert sum(sizes)<=4
    a[side].append(dict(grouped=sizes,singletons=4-sum(sizes),elapsed_ms=record['metrics']['elapsed_s']*1000))
assert all(len(v)==4 for v in a.values());write_json(r/'train-dispatch.json',a)
print(a)
