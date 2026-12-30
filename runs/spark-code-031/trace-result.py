import json
from collections import Counter,defaultdict
from pathlib import Path
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def inspect(d,split):
    rows=[json.loads(l) for l in (d/split/'head.log').read_text().splitlines() if l.startswith('{')]
    held=defaultdict(list)
    for row in rows:
        if 'draft_slot' in row:
            key=row['draft_slot'],row['begin']
            assert len(held[key])==row['j']
            held[key].append(row['token'])
    summary=next(x for x in rows if 'steps' in x and 'requests' in x)
    return dict(rounds=summary['steps'],held_tokens=sum(map(len,held.values())),verified_drafts=summary['drafted'],accepted=summary['accepted'],
                tokens=summary['tokens'],depth_histogram=dict(sorted(Counter(map(len,held.values())).items())),
                answers={x['name']:[x['reason'],x['reply'],x['token_sha']] for x in rows if 'reply' in x}),held

results={}
for split in ('train','transfer'):
    p,a=inspect(r.with_name('spark-code-029')/'trace',split)
    c,b=inspect(r/'trace',split)
    assert len(p['answers'])==4 and p['answers']==c['answers']
    assert (r/'trace'/split/'checked.json').exists()
    changes=[dict(slot=k[0],position=k[1],parent=len(a[k]),child=len(b[k]),prefix_equal=a[k][:min(len(a[k]),len(b[k]))]==b[k][:min(len(a[k]),len(b[k]))]) for k in sorted(a.keys() & b.keys()) if len(a[k])!=len(b[k])]
    results[split]=dict(parent=p,candidate=c,changed_at_shared_prefixes=changes,common_starts=len(a.keys() & b.keys()),parent_starts=len(a),candidate_starts=len(b))
write_json(r/'trace-result.json',results)
for s,g in results.items():
    print(s,[(x,g['parent'][x],g['candidate'][x]) for x in ('rounds','held_tokens','verified_drafts','accepted')],len(g['changed_at_shared_prefixes']))
