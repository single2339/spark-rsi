import json,math
from collections import Counter,defaultdict
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
raw=[]
for line in (r/'trace/head.log').read_text().splitlines():
    if line.startswith('{'):raw.append(json.loads(line))
answers={x['name']:x for x in raw if 'reply' in x}
jobs=json.loads((r/'trace/jobs.json').read_text())
assert len(answers)==len(jobs) and all(answers[j['name']]['equal'] and answers[j['name']]['token_sha']==j['expect_sha'] and answers[j['name']]['reason']=='stop' for j in jobs)
def prefix(xs,ys):
    for i,(x,y) in enumerate(zip(xs,ys)):
        if x!=y:return i
    return min(len(xs),len(ys))
shadows={};last={};obs=[]
for x in raw:
    if 'shadow' in x:
        shadows[x['shadow']]=x;continue
    if 'window' not in x:continue
    name=x['window'];at=x['pos']-x['plen'];ans=answers[name]['reply'];ids=x['ids'];targets=x['target']
    assert ans[at]==ids[0] and len(ids)==len(targets) and at>=0
    future=ans[at+1:]
    accepted=prefix(ids[1:],future)
    assert prefix(ids[1:],targets)>=accepted and (accepted==len(future) or targets[accepted]==future[accepted])
    stale=[]
    if name in last:
        prev,correct,old=last[name];assert at==prev+1+correct
        stale=old[correct+1:]
    last[name]=at,accepted,targets
    xs=shadows;shadows={}
    active=None
    if xs:
        assert set(xs)=={3,5,8} and all(s['q']==x['pos'] and s['seed']==ids[0] for s in xs.values())
        steps=xs[3]['steps'];active=3 if steps<=3 else (5 if steps<=5 else 8)
        assert xs[active]['ids'][:x['held']]==ids[1:1+x['held']]
    obs.append(dict(name=name,at=at,accepted=accepted,issued=len(ids)-1,held=x['held'],future=future[:8],active=active,shadow=xs,stale=stale))
assert sum(x['accepted'] for x in obs)==sum(x['accepted'] for x in answers.values())
assert sum(x['issued'] for x in obs)==sum(x['drafted'] for x in answers.values())
miss=Counter();hit=Counter();widthscore=defaultdict(lambda:[0,0,0])
for x in obs:
    n=x['issued'];a=x['accepted']
    if n==0:miss['no_draft']+=1
    elif a==n:miss['all_accepted']+=1
    elif x['future'][-1:]==[1] and a==len(x['future']):miss['EOS_before_window_end']+=1
    else:miss['first_wrong_'+str(a+1)]+=1
    for j in range(min(n,len(x['future']))):
        if a<j:break
        hit['reached_'+str(j+1)]+=1
        if a>j:hit['right_'+str(j+1)]+=1
    if not x['shadow']:continue
    real=x['shadow'][x['active']]
    for w,s in x['shadow'].items():
        common=min(w,real['steps'],len(x['future']))
        label=f"{x['active']}->{w}"
        dest=widthscore[label];dest[0]+=1;dest[1]+=prefix(s['ids'][:common],x['future']);dest[2]+=prefix(real['ids'][:common],x['future'])
groups={}
for condition,lo,hi in [('all',-999,999),('low',-999,0),('mid',0,1),('high',1,999)]:
    xs=[x for x in obs if x['stale'] and x['shadow'] and lo<=x['shadow'][x['active']]['conf'][0]<hi]
    counts=Counter()
    for x in xs:
        neural=x['shadow'][x['active']]['ids'][0];t=x['future'][0];alt=x['stale'][0]
        counts['windows']+=1;counts['stale_first_correct']+=alt==t;counts['neural_first_correct']+=neural==t
        counts['both_wrong']+=alt!=t and neural!=t;counts['rescued']+=alt==t and neural!=t;counts['damaged']+=alt!=t and neural==t
    groups[condition]=dict(counts)
write_json(r/'observations.json',obs)
write_json(r/'diagnosis.json',dict(responses=len(answers),rounds=len(obs),issued=sum(x['issued'] for x in obs),accepted=sum(x['accepted'] for x in obs),miss=miss,conditional=hit,neural_widths=widthscore,recycle=groups))
print((r/'diagnosis.json').read_text())
