from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
inputs=[x['id'] for x in json.loads((r/'workloads.json').read_text())['train']]
read=lambda p:json.loads(p.read_text())
records=[json.loads(l) for l in (r/'api/dispatch.jsonl').read_text().splitlines()]
rows=[x for x in records if set(x['ids'])==set(inputs)]
assert len(rows)==8
result={'parent':[],'candidate':[]}
for i,row in enumerate(rows):
    pair=i//2;arm=('parent','candidate')[(i%2)^(pair%2)]
    sample=read(r/'api/train'/f"{pair}-{'baseline' if arm=='parent' else 'candidate'}.json")
    groups=row['groups']['head']
    assert groups==row['groups']['worker'] and sample['engine_profile']['build']==arm
    result[arm].append(dict(pair=pair,group_shapes=[(x['group_prefill'],x['input_rows']) for x in groups],
                             elapsed_ms=sample['metrics']['elapsed_s']*1000,rounds={x['id']:x['speculative']['rounds'] for x in sample['rows']}))
write_json(r/'admission.json',result)
print({a:[x['group_shapes'] for x in v] for a,v in result.items()})
