import json,subprocess,sys
from collections import Counter
from pathlib import Path
from statistics import mean,median
from build import build,cfg
from package import make,options,fixed
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda path:json.loads(Path(path).read_text())
def call(script,*args):
    subprocess.run([sys.executable,'-u',str(r/script),*args],check=True)
def screen(arm,action):
    out=r/arm/action
    if not (out/'health-after.json').exists():call('service.py',action,arm)
    if arm!='solo-006':assert all(read(out/'execution.json').values())
    return read(out/'result.json')
def measure(arm,split):
    out=r/arm/('phases-'+split)
    if not (out/'health-after.json').exists():call('profile.py',arm,split)
    d=read(out/'profile.json')
    if arm not in ('TRACE','solo-006'):
        assert all('rsi solo '+arm in (out/(rank+'.log')).read_text() for rank in ('head','worker'))
    requests=[x for x in d['head'] if 'reply' in x]
    p=next(x['profile'] for x in d['head'] if 'profile' in x)
    result=dict(rounds=p['rounds'],target_forward_ms=p['forward_ms'],step_ms=p['step_ms'],tokens=sum(len(x['reply']) for x in requests),drafted=sum(x['drafted'] for x in requests),accepted=sum(x['accepted'] for x in requests))
    trace=[x for x in d['head'] if 'verify_request' in x]
    if trace:
        for x in requests:
            rows=[y for y in trace if y['verify_request']==x['request']]
            assert len(rows)==x['rounds'] and rows[0]['before']+sum(y['committed'] for y in rows)==len(x['reply'])
            assert [y['before']+y['committed'] for y in rows[:-1]]==[y['before'] for y in rows[1:]]
        assert len(trace)==p['rounds']
        times=sorted(x['forward_ns']/1e6 for x in trace)
        result.update(forward_mean_ms=mean(times),forward_p50_ms=median(times),forward_p95_ms=times[(len(times)*95-1)//100],commit_hist=dict(Counter(x['committed'] for x in trace)),per_round=mean(x['committed'] for x in trace))
    else:result['per_round']=(result['tokens']-len(requests))/p['rounds']
    result['moe_ms']=next(i['phases_ms']['moe'] for i in d['head'] if 'phases_ms' in i)
    write_json(out/'metrics.json',result)
    return result,{x['name']:x['reply'] for x in requests}
def propose(j,hist):
    out=r/f'round-{j}.json'
    if out.is_file():return read(out)
    choices={k:v for k,v in options.items() if k not in hist}
    if j==3:
        valid=[k for k in options if hist[k].get('quality')]
        if not valid:raise RuntimeError('No token-correct grouping available for specialization')
        parent=max(valid,key=lambda k:hist[k]['tps'])
        choices={'FIXED'+parent:fixed}
    msg=f"""You are RSI tuning TensorFold target verification on two GB10s, one Chinese QA request at a time. Goal 120 post-first tokens/s with exact IDs. Each 1-4 row window has 7 slots per row. Current fused prep uses CTA0 parallel quadratic scans and atomic count. Rotation happens in the other CTAs. Inspired by spark-engine v0.3.22 small-window warp groups, use match_any for membership and ballots for count, retaining sorted IDs, original order of members, invalid rows and rotation. Measurements (training only): {json.dumps(hist)}. Choose the next untested code specialization from {json.dumps(choices)}. Explain whether group overhead can account for the full gap. Return a JSON object with candidate, rationale, failure_condition. Each explanation must be one sentence under 20 words. Target step budget is committed tokens per round divided by 120."""
    body=dict(model=cfg['model'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=450,chat_template_kwargs={'thinking':False})
    write_json(r/f'round-{j}-input.json',body)
    with pair_lock(),bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:reply=json.load(f)
    write_json(r/f'round-{j}-response.json',reply)
    proposal=json.loads(reply['choices'][0]['message']['content'].strip().strip(chr(96)).removeprefix('json').strip())
    assert proposal['candidate'] in choices
    write_json(out,proposal);return proposal
def run():
    base=screen('solo-006','screen')
    from build import compile_patch
    diagnostic=r/'TRACE'
    if not diagnostic.exists():
        make('TRACE','Record target forward time and committed output count per verification round.')
    if not (diagnostic/'build/builds.json').exists():
        compile_patch(cfg,diagnostic,diagnostic/'build')
    obs,_=measure('TRACE','train')
    hist={'solo-006':dict(**base['scores']['A'],profile=obs)}
    for j in [1,2,3]:
        proposal=propose(j,hist);arm=proposal['candidate'];d=r/arm
        print('round',j,arm,flush=True)
        if not d.exists():make(arm,proposal['rationale'])
        if not (d/'build/head-build.json').exists():build(arm)
        if not (d/'audit.json').exists():call('audit.py',arm)
        result=screen(arm,'screen')
        obs,seq=measure(arm,'train')
        _,ref=measure('TRACE','train')
        assert seq.keys()==ref.keys()
        quality=seq==ref and result['match']
        hist[arm]=dict(**result['scores']['B'],profile=obs,quality=quality)
        write_json(r/f'measured-{j}.json',hist[arm]);print(hist[arm],flush=True)
    arms=[k for k,v in hist.items() if v.get('quality')]
    if not arms:
        write_json(r/'decision.json',dict(selected=None,qualified=False,reason='training token mismatch'));return
    best=max(arms,key=lambda k:hist[k]['tps'])
    write_json(r/'selection.json',dict(selected=best,history=hist))
    first=screen(best,'confirm'); tests=[first]
    if min(first['pairs'])<=1<=max(first['pairs']):tests.append(screen(best,'kernel-repeat'))
    rows=[x for t in tests for x in t['rows']]
    def score(rows):
        n=sum(x['usage']['completion_tokens'] for x in rows);return dict(tps=(n-len(rows))/sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in rows),e2e=n/sum(x['e2e_s'] for x in rows),tokens=n)
    scores={k:score([x for x in rows if x['arm']==k]) for k in 'AB'}
    a,ref=measure('TRACE','independent');b,seq=measure(best,'independent')
    sig={};quality=ref==seq and all(t['match'] for t in tests)
    for x in rows:
        s=[x['text'],x['engine']['token_sha'],x['usage'],x['finish_reason']];quality=quality and sig.setdefault(x['id'],s)==s
    assert ref.keys()==set(sig)
    for arm,tag in [('TRACE','A'),(best,'B')]:
        records=read(r/arm/'phases-independent/profile.json')['head']
        for x in records:
            if 'reply' in x:
                assert sig[x['name']][1]==x['token_sha'] and sig[x['name']][2]['completion_tokens']==len(x['reply'])
    from verify_wall import measure_wall
    a['verify_wall']=measure_wall('TRACE',ref)
    b['verify_wall']=measure_wall(best,ref)

    write_json(r/'decision.json',dict(selected=best,qualified=quality and scores['B']['tps']>scores['A']['tps'],quality=quality,scores=scores,verification={'A':a,'B':b},pairs=[v for t in tests for v in t['pairs']],reached_120=scores['B']['tps']>=120))
if __name__=='__main__':run()
