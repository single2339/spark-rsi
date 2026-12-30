import json
from pathlib import Path
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(p):
    return json.loads(p.read_text())
f=read(r/'final.json')
scores=f['independent']['test']
parent=scores['original-vs-035']['rps']
child=scores['original-vs-compact']['rps']['compact']
rows={}
for s in ('train','validation','test'):
    part=f['independent']['test'] if s=='test' else f['development'][s]
    x=part['035-vs-compact']
    rows[s]=dict(paired_gain=x['mean_gain'],direction=[round(100*g,2) for g in x['relative_gains']],exact=x['signature_match'],rps=x['rps'])
write_json(r/'summary.json',dict(recommended=f['recommended'],deployed=f['deployed'],splits=rows,
           independent_rps={**parent,'040':child},independent_035_ratio=parent['035']/parent['original'],
           independent_040_ratio=child/parent['original'],independent_5x_goal_rps=5*parent['original']))
