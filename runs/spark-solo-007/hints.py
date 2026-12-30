from collections import Counter
from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
obs=json.loads((r/'shadow/observations.json').read_text());data={}
for strength in [.25,.5,.75,1.,1.5,2.,3.]:
    c=Counter()
    for o in obs:
        if not o['stale'] or len(o['mode'])==0:continue
        hint=o['stale'][0];c['available']+=1
        if hint==o['first']:continue
        if hint not in o['top']:
            c['outside_unknown']+=o['values'][0]-o['values'][-1]<=strength
            continue
        rank=o['top'].index(hint)
        if o['values'][0]-o['values'][rank]>=strength:continue
        c['changed']+=1;c['rescued']+=hint==o['truth'];c['damaged']+=o['first']==o['truth']
    data[str(strength)]=dict(c)
write_json(r/'hint-replay.json',data);print(data)
