import json,statistics
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent/'measure'
def read(p):return json.loads(Path(p).read_text())
def logs(role):
    if (r/'profile.json').exists():return read(r/'profile.json')[role]
    return [json.loads(line) for line in (r/f'{role}.log').read_text().splitlines() if line.startswith('{"gate_replay"')]
result={}
for role in ('head','worker'):
    data=[x for x in logs(role) if 'gate_replay' in x]
    assert len(data)==160
    bins={}
    for l in range(40):
        t=[x for x in data if x['gate_replay']==l];assert [x['folded'] for x in t]==[False,True,True,False]
        assert all(x['ms']>0 and x['nonfinite']==0 for x in t)
        assert t[-1]['different']==0
        key=str((t[0]['rows'],t[0]['ri']))
        z=bins.setdefault(key,{'layers':0,'mma_ms':0,'rows_ms':0,'faster_layers':0,'different':0,'words':0})
        a=(t[0]['ms']+t[3]['ms'])/2;b=(t[1]['ms']+t[2]['ms'])/2
        z['layers']+=1;z['mma_ms']+=a;z['rows_ms']+=b;z['faster_layers']+=b<a;z['different']+=t[1]['different'];z['words']+=t[1]['words']
    result[role]=bins
write_json(r/'gate-summary.json',result)
print(result)
