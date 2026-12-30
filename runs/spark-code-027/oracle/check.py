"""Repeat the full raw target backbone with and without the new GPU path in one TP=2 process."""
from pathlib import Path
from statistics import mean
import json,sys
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
source=read('runs/spark-code-024/oracle/protocol.json')
prior=read('runs/spark-code-024/oracle/result.json')
expected=prior['ranks']['head'][2]['predicted']
assert sum(map(len,expected))==32
arms=[0,1,0,1,1,0,1,0,0,1]
requests=[dict(q,name=f'g{group}-q{index}') for group in range(len(arms)) for index,q in enumerate(source['requests'][8:12])]
write_json(r/'protocol.json',dict(arms=arms,requests=requests,profile=source['profile'],oracle=True,excluded_warmup=2,baseline='same executable with routed16 disabled',target_ms=prior['target_ms']))
out=r/'measure'
if not (out/'head.log').exists():
    replay(read('domains/spark/engine-config.json'),source['profile'],read(r/'trace-build.json')['sha256'],requests,out)
ranks={}
for rank in ('head','worker'):
    records=[json.loads(l) for l in (out/(rank+'.log')).read_text().splitlines() if l.startswith('{')]
    bursts=[]
    for x in records:
        if 'perfect_draft_backbone_ns' in x:
            bursts.append(dict(arm=x['arm'],layers=x['routed_layers'],ms=x['perfect_draft_backbone_ns']/1e6,rows=x['rows'],predicted=[[] for _ in expected]))
        elif 'perfect_draft_stream' in x:
            seq=bursts[-1]['predicted'][x['perfect_draft_stream']]
            assert len(seq)==x['offset'];seq.append(x['token'])
    assert len(bursts)==len(arms)
    for b,a in zip(bursts,arms):
        assert b['arm']==a and b['layers']==a*40 and b['rows']==239 and b['predicted']==expected and b['ms']>0,(rank,b)
    samples=[[b['ms'] for b in bursts[2:] if b['arm']==a] for a in (0,1)]
    ranks[rank]=dict(samples_ms=samples,baseline_ms=mean(samples[0]),candidate_ms=mean(samples[1]),phase_speedup=mean(samples[0])/mean(samples[1]),target_budget_multiple=mean(samples[1])/prior['target_ms'],predictions_checked=sum(sum(map(len,b['predicted'])) for b in bursts))
write_json(r/'result.json',dict(ranks=ranks,target_ms=prior['target_ms'],answers_injected=True,deployable=False,timing='Entire 40-layer backbone only. Excludes draft generation, language-model head, sampling, API and profiling output.'))
print(ranks)
