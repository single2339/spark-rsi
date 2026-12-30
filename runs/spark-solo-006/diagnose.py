import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
mode=sys.argv[1] if len(sys.argv)>1 else 'trace'
def records(rank):
    return [json.loads(s) for s in (r/mode/(rank+'.log')).read_text().splitlines() if s.startswith('{')]
def prefix(x,y):
    return next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))
raw=records('head')
answers={x['name']:x for x in raw if 'reply' in x}
jobs=json.loads((r/mode/'jobs.json').read_text())
assert len(answers)==len(jobs) and all(answers[j['name']]['token_sha']==j['expect_sha'] and answers[j['name']]['equal'] and answers[j['name']]['reason']=='stop' for j in jobs)
prompts={j['name']:j['prompt'] for j in jobs}
stages=Counter(); result=Counter(); byname=defaultdict(Counter); buckets=defaultdict(Counter); probes=defaultdict(Counter)
alts=[0,.5,.8,1.,1.2,1.5,2.]
worker=iter([x for x in records('worker') if 'cal' in x])
draft=None; alternate=[]
for x in raw:
    if 'cal' in x:
        peer=next(worker)
        assert all(x[k]==peer[k] for k in ['cal','j','prev','prod'])
        best=[max((a,b),key=lambda z:z[1])[0] for a,b in zip(x['best'],peer['best'])]
        assert best[3]==x['prod'],(x,best)
        alternate.append(best)
    if 'draft' in x:
        draft=x
    if 'window' not in x:continue
    name=x['window'];pos=x['pos']-x['plen'];future=answers[name]['reply'][pos+1:]
    actual=x['ids'][1:];a=prefix(actual,future);n=len(actual)
    assert (prefix(actual,x['target'])==a or a==len(future))
    byname[name].update(rounds=1,drafted=n,accepted=a)
    if a==n:result['fully_accepted' if n else 'no_draft']+=1
    elif a==len(future):result['terminated']+=1
    else:result[f'first_rejection_{a+1}']+=1
    for j in range(n):
        stages[f'issued_{j+1}']+=1
        if j<=a and j<len(future):
            stages[f'reached_{j+1}']+=1
            stages[f'accepted_{j+1}']+=j<a
    if draft:
        assert draft['seed']==x['ids'][0] and draft['draft']==x['pos']
        assert draft['ids'][:x['held']]==actual[:x['held']]
        if n==x['held']:
            neural=draft['ids'];oracle=prefix(neural,future)
            stages['available_neural']+=len(neural);stages['trimmed_neural']+=len(neural)-n
            stages['extra_matching_trimmed_prefix']+=max(0,oracle-n)
            probs=1.
            for j,c in enumerate(draft['conf']):
                probs/=1+math.exp(-c)
                if j>=n and j<=oracle and j<len(future):
                    b=buckets[f'position{j+1}_p{int(probs*10)/10:.1f}'];b['eligible']+=1;b['correct']+=j<oracle
            if alternate:
                assert len(neural)==len(alternate)
                for j,ids in enumerate(alternate):
                    if j>oracle or j>=len(future):break
                    for alpha,t in zip(alts,ids):
                        row=probes[f'{j+1}/{alpha}'];row['observed']+=1
                        row['rescued']+=t==future[j] and neural[j]!=t
                        row['damaged']+=t!=future[j] and neural[j]==future[j]
                        row['correct']+=t==future[j]
    draft=None;alternate=[]
assert next(worker,None) is None
for name,v in byname.items():
    assert all(v[k]==answers[name][k] for k in v),(name,v,answers[name])
out=dict(requests=len(answers),totals=dict(sum(byname.values(),Counter())),windows=result,positions=stages,trimmed=buckets,markov=probes)
write_json(r/mode/'diagnosis.json',out)
print(json.dumps(out,ensure_ascii=False))
