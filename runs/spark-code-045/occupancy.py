"""Count scheduled and necessary projection CTAs on matching two-rank prefill routes."""
from collections import Counter,defaultdict
from pathlib import Path
import base64,json,struct
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def rows(p):
    return [json.loads(l) for l in p.open() if l.startswith('{"rsi_moe_layer"') and json.loads(l)['kind']==0]
result={}
for case in ('train','transfer034','transfer039'):
    src=r.with_name('spark-code-041')/'identity'/case
    h=rows(src/'head.log');assert h==rows(src/'worker.log') and len(h)==160
    members=defaultdict(Counter)
    for v in h:
        ids=struct.iter_unpack('<7i',base64.b64decode(v['pick'],validate=True))
        for row in ids:
            assert len(set(row))==7 and row[-1]==384
            members[v['rsi_moe_layer']].update(row)
    layers=[]
    for li,c in sorted(members.items()):
        p=sum(c.values());routed=p//7
        assert p==routed*7 and c[384]==routed
        vals={}
        for proj,tile,cols in [('gate_up',64,2*1152//64),('down',32,5120//128)]:
            possible=(p+min(p,385)*(tile-1))//tile
            active=sum((n+tile-1)//tile for n in c.values())
            assert active<=possible
            vals[proj]={'launched':cols*possible,'active':cols*active}
        layers.append(dict(layer=li,rows=routed,**vals))
    launched=sum(v[q]['launched'] for v in layers for q in ('gate_up','down'))
    active=sum(v[q]['active'] for v in layers for q in ('gate_up','down'))
    result[case]=dict(launched=launched,active=active,empty_fraction=1-active/launched,layers=layers)
write_json(r/'occupancy.json',dict(scope='Grouped prefill in the recorded four-request run. Counts include all column blocks and both gate/up matrices. An empty CTA need only check a sentinel and return; counts do not measure time.',cases=result))
