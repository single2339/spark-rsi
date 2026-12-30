import json,math
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
rows=[json.loads(line) for line in (r/'trace/head.log').read_text().splitlines() if line.startswith('{')]
ans={x['name']:x['reply'] for x in rows if 'reply' in x}
data=[];d=None
for x in rows:
    if 'draft' in x:d=x
    if 'window' not in x:continue
    n=len(x['ids'])-1
    if d and n==x['held'] and n<len(d['ids']):
        future=ans[x['window']][x['pos']-x['plen']+1:]
        correct=future[:n+1]==d['ids'][:n+1]
        p=math.prod(1/(1+math.exp(-v)) for v in d['conf'][:n+1])
        data.append((p,correct,x['window']))
    d=None
out={}
for t in [.1,.125,.15,.175,.2,.225,.25]:
    z=[x for x in data if x[0]>=t]
    out[str(t)]=dict(extra_rows=len(z),additional_accepted=sum(x[1] for x in z),prompts=len(set(x[2] for x in z)))
write_json(r/'margin-replay.json',out);print(out)
