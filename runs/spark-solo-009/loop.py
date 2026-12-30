import json,subprocess,sys
from pathlib import Path
from collections import Counter
from statistics import mean
from build import build,cfg
from package import make,options
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
def call(script,*args):
    subprocess.run([sys.executable,'-u',str(r/script),*args],check=True)
def screen(arm,action):
    out=r/arm/action
    if not (out/'health-after.json').exists():call('service.py',action,arm)
    if arm!='solo-006':assert all(read(out/'execution.json').values())
    return read(out/'result.json')
def replay(arm,split,wall):
    out=r/arm/(('wall-' if wall else 'phases-')+split)
    if not (out/'health-after.json').exists():call('profile.py',arm,split,*(['--wall'] if wall else []))
    data=read(out/'profile.json')
    if arm not in ('SPLIT','TRACE'):
        assert all('rsi solo '+arm in (out/(rank+'.log')).read_text() for rank in data)
    req=[x for x in data['head'] if 'reply' in x]
    updates=[x for x in data['head'] if 'verify_request' in x]
    for x in req:
        rows=[y for y in updates if y['verify_request']==x['request']]
        assert len(rows)==x['rounds'] and rows[0]['before']==1 and rows[-1]['before']+rows[-1]['committed']==len(x['reply'])
        assert all(a['before']+a['committed']==b['before'] for a,b in zip(rows,rows[1:]))
        assert x['reason']=='stop'
    n=len(updates)
    head=next(x['profile'] for x in data['head'] if 'profile' in x)
    assert n==head['rounds']==sum(x['rounds'] for x in req)
    times=sorted(y['verify_ns']/1e6 for y in updates)
    assert all(y['verify_ns']>=y['forward_ns']>0 for y in updates)
    count=sum(y['committed'] for y in updates)
    metric=dict(rounds=n,tokens=sum(x['tokens'] for x in req),committed=count,per_round=count/n,verify_ms=mean(times),verify_p95_ms=times[(95*n-1)//100],forward_ms=mean(y['forward_ns'] for y in updates)/1e6,step_ms=head['step_ms'],distribution=dict(Counter(y['committed'] for y in updates)))
    if not wall:
        ranks={}
        for role,items in data.items():
            clock=next(x['round_clock_us'] for x in items if 'round_clock_us' in x);assert clock['rounds']==n
            ranks[role]={k:round(v[0]/1000,4) for k,v in clock.items() if k!='rounds'}
            assert all(clock[k][1]==40 for k in ['expert_gate_up','expert_down','expert_prep','gather_a','gather_m'])
        metric['rank_ms']=ranks
    write_json(out/'metrics.json',metric)
    return metric,{x['name']:x['reply'] for x in req}
def proposal(i,history,top):
    path=r/f'round-{i}.json'
    if path.exists():return read(path)
    choices={k:v for k,v in options.items() if k not in history}
    evidence={k:{a:v[a] for a in v if a in ('http_tps','gate_ms','verify_ms','per_round','quality')} for k,v in history.items()}
    msg=f"""RSI, choose one localized TensorFold gate/up source patch on two GB10s. Use the measured Chinese QA training data only. Largest kernel per GPU is tf_solo_gate_up; seed diagnostics {top}; sequential trial evidence {evidence}. Target 120 post-first tok/s, identical greedy token IDs. Choose an untested candidate from {choices}. Return JSON only: candidate, rationale and failure_condition. Each explanation at most 18 words."""
    body=dict(model=cfg['model'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=400,chat_template_kwargs={'thinking':False})
    write_json(r/f'round-{i}-input.json',body)
    with pair_lock(),bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:reply=json.load(f)
    write_json(r/f'round-{i}-response.json',reply)
    raw=reply['choices'][0]['message']['content']
    p=json.loads(raw[raw.index('{'):raw.rindex('}')+1]);assert p['candidate'] in choices
    write_json(path,p);return p
def score(rows):
    n=sum(x['usage']['completion_tokens'] for x in rows)
    return dict(tokens=n,tps=(n-len(rows))/sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in rows),e2e=n/sum(x['e2e_s'] for x in rows))
def check_http(xs,dir):
    req={q['name']:q for q in read(dir/'profile.json')['head'] if 'reply' in q}
    return all(x['id'] in req and req[x['id']]['token_sha']==x['engine']['token_sha'] and req[x['id']]['tokens']==x['usage']['completion_tokens'] and x['finish_reason']=='stop' for x in xs)
def run():
    if (r/'decision.json').exists():return
    http=screen('solo-006','screen')
    split,ref=replay('SPLIT','train',False)
    if not (r/'timeline/metrics.json').exists():call('timeline.py')
    ns=read(r/'timeline/metrics.json')
    top={}
    for rank,ph in split['rank_ms'].items():
        assert max(ph,key=ph.get)=='expert_gate_up'
        assert max(ns[rank]['exclusive_kernel_ms'],key=ns[rank]['exclusive_kernel_ms'].get)=='tf_solo_gate_up'
        top[rank]={k:ph[k] for k in ('expert_gate_up','expert_down','expert_prep','gather_a','gather_m')}
        top[rank]['exclusive_gate_ms']=ns[rank]['exclusive_kernel_ms']['tf_solo_gate_up']
    low,ref0=replay('TRACE','train',True)
    assert ref0==ref and check_http(http['rows'],r/'SPLIT/phases-train')
    def record(http,phase,wall,quality):
        return dict(http_tps=http['tps'],e2e=http['e2e'],quality=quality,gate_ms={k:v['expert_gate_up'] for k,v in phase['rank_ms'].items()},verify_ms=wall['verify_ms'],forward_ms=wall['forward_ms'],per_round=wall['per_round'])
    hist={'solo-006':record(http['scores']['A'],split,low,True)}
    for i in (1,2,3):
        p=proposal(i,hist,top);arm=p['candidate'];d=r/arm;print('trial',i,arm,flush=True)
        if not d.exists():make(arm,p['rationale'])
        if not (d/'build/head-build.json').exists():build(arm)
        result=screen(arm,'screen')
        timing,seq=replay(arm,'train',False)
        low2,seq2=replay(arm,'train',True)
        quality=result['match'] and seq==seq2==ref and check_http(result['rows'],d/'wall-train')
        hist[arm]=record(result['scores']['B'],timing,low2,quality)
        write_json(r/f'measured-{i}.json',hist[arm]);print(hist[arm],flush=True)
    valid=[k for k in hist if k!='solo-006' and hist[k]['quality']]
    if not valid:
        write_json(r/'decision.json',dict(selected=None,qualified=False,reason='no token-correct candidate'));return
    arm=max(valid,key=lambda k:hist[k]['http_tps'])
    write_json(r/'selection.json',dict(selected=arm,development=hist,gate='highest development HTTP decode speed among token-exact source candidates'))
    first=screen(arm,'confirm');tests=[first]
    if min(first['pairs'])<=1<=max(first['pairs']):tests.append(screen(arm,'kernel-repeat'))
    rows=[x for t in tests for x in t['rows']]
    scores={k:score([x for x in rows if x['arm']==k]) for k in 'AB'}
    a,ref=replay('TRACE','independent',True);b,seq=replay(arm,'independent',True)
    sa,ref1=replay('SPLIT','independent',False);sb,seq1=replay(arm,'independent',False)
    audited=ref==ref1==seq==seq1
    quality=audited and all(t['match'] for t in tests) and check_http(rows,r/'TRACE/wall-independent') and check_http(rows,r/arm/'wall-independent')
    write_json(r/'decision.json',dict(selected=arm,qualified=quality and scores['B']['tps']>scores['A']['tps'],quality=quality,scores=scores,wall={'A':a,'B':b},split={'A':sa,'B':sb},pairs=[v for t in tests for v in t['pairs']],reached_120=scores['B']['tps']>=120))
if __name__=='__main__':run()
