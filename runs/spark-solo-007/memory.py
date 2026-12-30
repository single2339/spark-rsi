from collections import Counter,defaultdict
from pathlib import Path
from spark_rsi.evolve import write_json
import json
r=Path(__file__).parent
obs=json.loads((r/'shadow/observations.json').read_text());data={}
for source in ['correction','overguess','both']:
 for length in [1,4,8,16]:
  for gain in [1,2,4]:
   c=Counter();hist=defaultdict(list)
   for o in obs:
    events=hist[o['name']][-length:];bias=Counter()
    for guess,actual in events:
     if source!='overguess':bias[actual]+=gain
     if source!='correction':bias[guess]-=gain
    top=o['top'];scores=[v+bias[t] for t,v in zip(top,o['values'])]
    new=top[max(range(len(top)),key=scores.__getitem__)]
    outside=max([0]+[v for t,v in bias.items() if t not in top])
    c['unresolved']+=max(scores)<o['values'][-1]+outside
    c['rescued']+=new==o['truth'] and o['first']!=new
    c['damaged']+=new!=o['truth'] and o['first']==o['truth']
    if o['first']!=o['truth'] and o['issued']:hist[o['name']].append((o['first'],o['truth']))
   data[f'{source}/{length}/{gain}']=dict(c)
write_json(r/'memory-replay.json',data)
print(sorted(data.items(),key=lambda kv:kv[1]['rescued']-kv[1]['damaged'],reverse=True)[:12])
