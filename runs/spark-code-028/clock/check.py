"""Same-process ABBA/BAAB comparison of four naturally finished requests, excluding HTTP."""
from pathlib import Path
from statistics import mean
import json,sys
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
bits=int(read(r.parent/'train/result.json')['chosen'])
arms=[0,bits,0,bits,bits,0,bits,0,0,bits]
def run(split):
    ref=r.parent/split;proto=read(ref/'protocol.json');data=read(ref/'profile.json')
    reqs=proto['requests'];assert len(reqs)==4
    truth={a['name']:a for a in data['head'] if 'reply' in a and a['reason']=='stop'};assert len(truth)==4
    requests=[dict(q,name=f'g{g}-q{j}') for g in range(10) for j,q in enumerate(reqs)]
    out=r/split
    write_json(r/(split+'-protocol.json'),dict(arms=arms,requests=requests,profile=proto['profile'],binary=read(r/'trace-build.json')['sha256'],warmup_excluded=2))
    if not (out/'head.log').exists():replay(cfg,proto['profile'],read(r/'trace-build.json')['sha256'],requests,out)
    ranks={}
    for role in ['head','worker']:
        rec=[json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
        bursts=[x for x in rec if 'down_group' in x]
        assert len(bursts)==10 and [x['arm'] for x in bursts]==arms and [x['down_group'] for x in bursts]==list(range(1,11))
        if role=='head':
            completed=[x for x in rec if 'reply' in x]
            assert len(completed)==40
            for x in completed:
                j=int(x['name'].split('-q')[1]);t=truth[reqs[j]['name']]
                assert x['reply']==t['reply'] and x['token_sha']==t['token_sha'] and x['reason']=='stop'
            times=[x for x in rec if 'natural_group' in x];assert [x['natural_group'] for x in times]==list(range(1,11))
            for x,y in zip(bursts,times):x['engine_ms']=y['engine_ns']/1e6
        by={}
        for arm in (0,bits):
            samples=[x for x in bursts[2:] if x['arm']==arm]
            by[str(arm)]=dict(down_ms=mean(x['down_ms'] for x in samples),prefill_ms=mean(x['prefill_ns']/1e6 for x in samples))
            if role=='head':by[str(arm)]['engine_ms']=mean(x['engine_ms'] for x in samples)
        ranks[role]=dict(means=by,bursts=bursts)
    n,c=[ranks['head']['means'][str(a)] for a in [0,bits]]
    result=dict(ranks=ranks,answers_checked=40,control_down_share=n['down_ms']/n['engine_ms'],measured_engine_speedup=n['engine_ms']/c['engine_ms'],ceiling_if_down_free=n['engine_ms']/(n['engine_ms']-n['down_ms']),estimated_speedup_with_other_work_fixed=n['engine_ms']/(n['engine_ms']-n['down_ms']+c['down_ms']))
    write_json(out/'result.json',result);print(split,n,c,result['measured_engine_speedup'],flush=True)
for split in ('train','transfer'):run(split)
