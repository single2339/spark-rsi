import json,runpy
from pathlib import Path
p=Path(__file__).parent
helpers=runpy.run_path(str(p.parent/'copy-extension.py'))
extend=helpers['extend'];matched=helpers['matched']
read=helpers['read'];raw=read(p/'measure/profile.json')
requests=read(p/'measure/protocol.json')['requests']
replies={x['name']:x['reply'] for x in raw['head'] if 'reply' in x}
assert len(replies)==4
# Fixed before collection. Twelve proposals leave room for other active streams in a 20-row batch.
obs=[]
for x in raw['head']:
    if 'draft_slot' not in x:continue
    q=requests[x['draft_slot']]
    sequence=q['prompt']+replies[q['name']]
    assert sequence[x['q0']]==x['id']
    history=sequence[:x['q0']+1]
    draft=x['draft']
    candidate=extend(history,draft,True)[:12]
    future=sequence[len(history):]
    obs.append(dict(task=q['name'],anchor=x['q0'],native=matched(draft,future),
                    proposed=matched(candidate,future),length=len(candidate),changed=candidate!=draft))
assert len(obs)>=12
summary={q['name']:{'starts':len(rows),'changed':sum(x['changed'] for x in rows),
    'native':sum(x['native'] for x in rows),'span':sum(x['proposed'] for x in rows)}
    for q in requests if (rows:=[x for x in obs if x['task']==q['name']])}
(p/'measure/copy-proposals.json').write_text(json.dumps(dict(summary=summary,samples=obs),indent=2)+'\n')
print(summary)
