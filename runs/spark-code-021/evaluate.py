"""Score native forks at measured anchors. Gold tokens are visible only to the scorer."""
from pathlib import Path
import hashlib,json,math
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def prefix(ids,gold):
    return next((i for i,(a,b) in enumerate(zip(ids,gold)) if a!=b),min(len(ids),len(gold)))
def examples(out,ref):
    p,orig=read(out/'profile.json'),read(ref/'profile.json')
    requests=read(out/'protocol.json')['requests']
    assert requests==read(ref/'protocol.json')['requests']
    def replies(d):return {x['name']:x['reply'] for x in d['head'] if 'reply' in x and x['reason']=='stop'}
    answers=replies(orig)
    assert replies(p)==answers and len(answers)==4
    def events(role):
        rows=[x for x in p[role] if 'branch_slot' in x]
        table={(x['branch_slot'],x['q0'],x['fork']):x for x in rows}
        assert len(rows)==len(table)>0
        return table
    head,worker=events('head'),events('worker')
    assert head.keys()==worker.keys()
    starts={}
    for (s,q,j),x in head.items():
        y=worker[s,q,j]
        assert all(x[k]==y[k] for k in ('native','alternate','anchor','fork'))
        a,b=x['native'],x['alternate']
        assert a[:j]==b[:j] and a[j]!=b[j] and len(a)==len(b)
        t=requests[s]
        sequence=t['prompt']+answers[t['name']]
        assert sequence[q]==x['anchor']
        gold=sequence[q+1:q+1+len(a)+1]
        primary=max(x['local_primary'],y['local_primary'])
        second=max(x['local_secondary'],y['local_secondary'])
        assert math.isfinite(primary) and math.isfinite(second) and primary>=second
        key=(s,q)
        v=starts.setdefault(key,dict(slot=s,q0=q,name=t['name'],native=a,gold=gold,primary=prefix(a,gold),forks=[]))
        v['forks'].append(dict(j=j,alternate=b,margin=primary-second,confidence=x['confidence']))
    for v in starts.values():
        v['forks'].sort(key=lambda f:f['j'])
        assert [f['j'] for f in v['forks']]==list(range(len(v['native'])))
    fingerprint={n:hashlib.sha256(','.join(map(str,ids)).encode()).hexdigest() for n,ids in answers.items()}
    write_json(out/'quality.json',dict(tokens=sum(map(len,answers.values())),fingerprints=fingerprint,exact=True))
    return list(starts.values())
def gains(v,f,depth):
    j=f['j']; gold=v['gold']; a=f['alternate'][:j+depth]
    accepted=max(0,prefix(a,gold)-v['primary'])
    # An ordinary target call also emits the first mismatch or one bonus ID.
    committed=max(0,min(prefix(a,gold)+1,len(gold))-min(v['primary']+1,len(gold)))
    return accepted,committed,len(a)-j
def score(data,policy):
    field,cap,depth=policy
    hits=tokens=commits=rows=0
    for v in data:
        f=min(v['forks'],key=lambda f:(f[field],f['j']))
        if f[field]>cap:continue
        hits+=1
        a,c,k=gains(v,f,depth)
        tokens+=a;commits+=c;rows+=k
    return dict(branches=hits,accepted_gain=tokens,committed_gain=commits,extra_target_rows=rows)
def choose(data):
    options=[('margin',-1,1)]
    for field in ['margin','confidence']:
        caps={min(f[field] for f in v['forks']) for v in data}
        options.extend((field,c,d) for c in sorted(caps) for d in (1,2,8))
    def key(p):
        s=score(data,p)
        return s['committed_gain'],-s['extra_target_rows'],s['accepted_gain']
    return max(options,key=key)
def summarize(out,reference,train=False):
    data=examples(out,reference)
    write_json(out/'branches.json',data)
    policy=choose(data) if train else read(r/'train/summary.json')['policy']
    bounds=[max((gains(v,f,8) for f in v['forks']),key=lambda g:(g[1],g[0])) for v in data]
    s=dict(policy=policy,score=score(data,policy),starts=len(data),native_accepted=sum(v['primary'] for v in data),
           misses=sum(v['primary']<min(len(v['native']),len(v['gold'])) for v in data),
           all_forks=len([f for v in data for f in v['forks']]),
           oracle_accepted_gain=sum(x[0] for x in bounds),oracle_committed_gain=sum(x[1] for x in bounds),
           exhaustive_extra_rows=sum(len(v['native'])-f['j'] for v in data for f in v['forks']))
    write_json(out/'summary.json',s)
    print(out.name,s,flush=True)
