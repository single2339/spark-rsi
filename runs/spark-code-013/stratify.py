"""Associate recorded split batches with their original AB/BA pairs; never replace the promotion gate."""
from pathlib import Path
import json
r=Path(__file__).parent
records=[json.loads(line) for line in (r/'api/dispatch.jsonl').read_text().splitlines()]
rows=[x['groups']['head'] for x in records if x['ids'][0]=='engine-train-sequence']
assert len(rows)==10
pairs=[]
for i in range(5):
    arms={}
    for j,arm in enumerate(('baseline','candidate') if i%2==0 else ('candidate','baseline')):
        sample=json.loads((r/f'api/train/{i}-{arm}.json').read_text())
        x=rows[2*i+j]
        arms[arm]=dict(grouped=[v['input_rows'] for v in x],goodput=sample['metrics']['goodput_rps'])
    assert all(arms[v]['grouped'] for v in arms)
    pairs.append(dict(pair=i+1,**arms,delta=arms['candidate']['goodput']/arms['baseline']['goodput']-1))
(r/'schedule.json').write_text(json.dumps(pairs,indent=2)+'\n')
print([(x['baseline']['grouped'],x['candidate']['grouped'],round(x['delta']*100,2)) for x in pairs])
