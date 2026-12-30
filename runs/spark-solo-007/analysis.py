from collections import Counter, defaultdict
import json,statistics,sys
from pathlib import Path
from spark_rsi.evolve import write_json
def records(d,name):
    return [json.loads(line) for line in (d/name).read_text().splitlines() if line.startswith('{')]
def analyze(d):
    raw=records(d,'head.log')
    answers={x['name']:x for x in raw if 'reply' in x}
    jobs=json.loads((d/'jobs.json').read_text())
    assert len(answers)==len(jobs) and all(answers[j['name']]['token_sha']==j['expect_sha'] and answers[j['name']]['equal'] and answers[j['name']]['reason']=='stop' for j in jobs)
    peer=iter(x for x in records(d,'worker.log') if 'top' in x)
    tot=Counter();rank=Counter();rankgroups=defaultdict(Counter);modes=defaultdict(Counter); prev={};obs=[]; per=defaultdict(Counter);perfirst=defaultdict(Counter)
    draft=None; top=[]; variants={}
    for x in raw:
        if 'mode' in x:variants[x['mode']]=x
        if 'top' in x:
            y=next(peer);assert y['top']==x['top'] and y['seed']==x['seed']
            top=sorted(x['best']+y['best'],key=lambda z:(-z[1],z[0]))[:8]
        if 'draft' in x:draft=x
        if 'window' not in x:continue
        q=x['pos'];s=x['window'];at=q-x['plen'];future=answers[s]['reply'][at+1:];ids=x['ids'];issued=len(ids)-1
        assert answers[s]['reply'][at]==ids[0] and len(ids)==len(x['target'])
        accepted=next((i for i,(a,b) in enumerate(zip(ids[1:],future)) if a!=b),min(issued,len(future)))
        if future:assert x['target'][0]==future[0]
        c=per[s];c.update(rounds=1,drafted=issued,accepted=accepted)
        previous=prev.get(s)
        if previous is not None:assert at==previous['at']+previous['accepted']+1
        lag=previous['pred'][previous['accepted']+1:] if previous else []
        if future:
            tot['eligible']+=1
            if issued:
                actual_hit=int(ids[1]==future[0])
                tot.update(issued=1,hits=actual_hit)
                perfirst[s].update(issued=1,hits=actual_hit)
                if x['held']==0:tot.update(host_first=1,host_hits=actual_hit)
        if draft and future:
            neural=draft['ids'][0];actual=future[0];hit=neural==actual
            assert draft['seed']==ids[0] and draft['draft']==q
            tot.update(proposed=1,proposed_hit=int(hit))
            if x['held']>0:assert neural==ids[1]
            if top:
                assert top[0][0]==neural and (set(variants)=={1,2,4,5,6,7,8} if len(draft['ids'])<=3 else not variants)
                assert all(z['q']==q and z['seed']==ids[0] for z in variants.values())
                k=next((j for j,(t,_) in enumerate(top,1) if t==actual),9)
                cls='correct' if hit else 'wrong'
                gap=top[0][1]-top[1][1];rank[k]+=1
                bucket='gap<0.5' if gap<.5 else ('gap<2' if gap<2 else 'gap>=2')
                rankgroups[bucket][cls]+=1
                entry=dict(name=s,at=at,issued=bool(issued),truth=actual,first=neural,conf=draft['conf'][0],gap=gap,rank=k,mode={m:v['first'] for m,v in variants.items()},prev_accept=previous['accepted'] if previous else -1,stale=lag[:1],top=[z[0] for z in top],values=[z[1] for z in top])
                obs.append(entry)
                for m,v in variants.items():
                    cand=v['first']
                    for grp,condition in [('all',True),('prior_miss',previous is not None and previous['accepted']==0),('prior_hit',previous is not None and previous['accepted']>0)]:
                        if condition:
                            row=modes[f'{m}/{grp}'];row.update(n=1,hit=int(cand==actual),rescue=int(cand==actual and not hit),damage=int(cand!=actual and hit))
        prev[s]=dict(at=at,accepted=accepted,pred=x['target']);draft=None;top=[];variants={}
    assert next(peer,None) is None
    for s,c in per.items():assert all(c[k]==answers[s][k] for k in c)
    assert set(per)==set(answers) and tot["issued"]>0, "Missing per-window records"
    counts=sum(per.values(),Counter());out=dict(requests=len(jobs),**counts,**tot,rate=tot['hits']/tot['issued'],all_rate=tot['proposed_hit']/tot['proposed'],coverage=tot['issued']/tot['eligible'])
    out.update(first_by_request=dict(perfirst),rank=dict(rank),gaps=dict(rankgroups),counterfactual=dict(modes))
    write_json(d/'metrics.json',out)
    if obs:write_json(d/'observations.json',obs)
    return out
if __name__=='__main__':print(analyze(Path(sys.argv[1])))
