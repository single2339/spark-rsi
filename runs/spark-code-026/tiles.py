"""Replay the same four retired inputs to count repeated gate/up tile payloads."""
from pathlib import Path
import json,sys
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
p=read(r/'access-protocol.json')
p['binary']=read('runs/spark-code-018/route/trace-build.json')['sha256']
write_json(r/'tiles-protocol.json',p)
out=r/'tiles'
if not (out/'head.log').exists():replay(read('domains/spark/engine-config.json'),p['profile'],p['binary'],p['requests'],out)
layers={}
for role in ['head','worker']:
    events=[json.loads(line) for line in (out/(role+'.log')).read_text().splitlines() if line.startswith('{')]
    layers[role]=[e for e in events if 'gate_traffic_layer' in e]
    if role=='head':
        ref=[json.loads(line) for line in (r/'access/head.log').read_text().splitlines() if line.startswith('{')]
        assert {e['name']:e['reply'] for e in ref if 'reply' in e}=={e['name']:e['reply'] for e in events if 'reply' in e}
assert layers['head']==layers['worker'] and len(layers['head'])==200
groups=[layers['head'][i:i+40] for i in range(0,200,40)]
assert groups[0]==groups[1]==groups[4] and groups[2]==groups[3]
outcomes={}
for key,ls in [('control',groups[1]),('ideal',groups[2])]:
    assert [a['gate_traffic_layer'] for a in ls]==list(range(40))
    assert all(a['rows']==(211 if key=='control' else 239) for a in ls)
    b=[sum(a['bytes'][i] for a in ls) for i in range(3)]
    outcomes[key]=dict(gate_up_unique_bytes=b[0],gate_up_16row_bytes=b[1],gate_up_32row_bytes=b[2],packing_savings_16_to_32=b[1]-b[2])
write_json(r/'tiles.json',dict(ranks_agree=True,results=outcomes,measure='Logical packed gate/up bytes per tile. Repeated logical bytes may hit cache.'))
print(outcomes)
