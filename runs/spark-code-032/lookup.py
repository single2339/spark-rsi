"""Best prefill-time prompt copy, granting free first token and oracle span starts."""
import json,runpy
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent;f=runpy.run_path(str(r/'fused-first.py'));d=f['d']
out={}
for spans in (1,2,4,8):
    caps=[];per=[]
    for s,q in enumerate(d['reqs']):
        source=q['prompt'];ix=sorted(d['paths'][s])[1:];target=[d['seq'][s][i] for i in ix]
        best={0};maxima=[]
        for _ in range(spans):
            following=best.copy()
            for pos in best:
                if pos==len(target):continue
                for start,x in enumerate(source):
                    if x!=target[pos]:continue
                    k=0
                    while pos+k<len(target) and start+k<len(source) and target[pos+k]==source[start+k]:
                        following.add(pos+k+1);k+=1
            best=following;maxima.append(max(best))
        caps.append(max(best));per.append(dict(request=q['name'],positions=caps[-1],remaining=len(target)-caps[-1]))
    x=f['estimate'](caps);bound=x['min_ms']-(x['merged_expert_GB']*1e9-d['prefill'])/273e6
    out[str(spans)]=dict(per_stream=per,lower_ms_for_any_shorter_prefix=bound,relative_to_budget=bound/d['goal'])
write_json(r/'lookup.json',dict(training_only=True,assumptions='First true input position per stream free. Oracle may choose arbitrary starts and lengths of up to N prompt-only contiguous token-ID spans, even reusing spans. Each stream must match consecutive true positions before native tail verification; no arbitrary bridging tokens. Grant all additional prefill reads and all drafting free. Oracle answers used for bound only.',cases=out))
print([(k,[a['positions'] for a in v['per_stream']],round(v['lower_ms_for_any_shorter_prefix'],1)) for k,v in out.items()])
