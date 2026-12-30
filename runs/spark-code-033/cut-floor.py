"""One common cross-stream cut in every capacity-48 schedule."""
import json,math,random,runpy,sys
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
b=runpy.run_path(str(r.with_name('spark-code-032')/'traffic-floor.py'))
# The prompt has already emitted the first token for free. Each non-EOS output, including that
# first token, must itself be fed once to predict its successor in a separate verification phase.
from collections import defaultdict
observed='--observed' in sys.argv
if observed:
    parser=runpy.run_path('runs/spark-code-030/expert-budget.py')['parse']
    rank_data={}
    for rank in ('head','worker'):
        lines=(r/'route-wide/train'/f'{rank}.log').read_text().splitlines()
        rank_data[rank]=parser([json.loads(l) for l in lines if l.startswith('{')])
    assert rank_data['head']==rank_data['worker']
    seen_sizes,waves=rank_data['head'];assert seen_sizes==b['sizes']
    live=[{} for _ in b['paths']]
    for vector,layers in waves:
        for j,(slot,pos,token) in enumerate(vector):
            assert pos not in live[slot] and token==b['seq'][slot][pos]
            live[slot][pos]=frozenset((li,e) for li,picks in layers.items() for e in picks[j])
    assert all(set(x)==set(y) for x,y in zip(live,b['paths']))
    b['paths']=live
W=48
pos=defaultdict(lambda:defaultdict(list))
for slot,path in enumerate(b['paths']):
    for i in sorted(path):
        for key in path[i]:pos[key][slot].append(i)
sizes=b['sizes'];weights={key:sizes[key[0]][key[1]] for key in pos}
idx={key:i for i,key in enumerate(weights)};unique=set(weights.values())
base={key:max(max(b['visits'](p,W) for p in by.values()),math.ceil(sum(map(len,by.values()))/W)) for key,by in pos.items()}
masks=[(v,sum(1<<idx[key] for key in weights if weights[key]==v and base[key]==1),
          sum(1<<idx[key] for key in weights if weights[key]==v and base[key]<=2)) for v in unique]
pre=[];suf=[]
for track in b['paths']:
    bits=[sum(1<<idx[key] for key in track[i]) for i in sorted(track)]
    prefix=[0];suffix=[0]
    for x in bits:prefix.append(prefix[-1]|x)
    for x in reversed(bits):suffix.append(suffix[-1]|x)
    pre.append(prefix);suf.append(suffix[::-1])
# Within the longest stream, a repeated key whose first and last position in one side
# differ by >=48 requires two calls on that side. The other streams have at most 31 positions each.
def extra(a,c):
    return sum(1<<idx[key] for key,by in pos.items() if 0 in by
               and len(p:=[v for v in by[0] if a<=v<c])>=2 and p[-1]-p[0]>=W)
start=min(b['paths'][0])
pct=[extra(start,start+i) for i in range(71)];sct=[extra(start+i,start+len(pre[0])-1) for i in range(71)]
lengths=[len(v)-1 for v in pre]
assert lengths==[70,32,25,25]
best=[None]*(sum(lengths)+1)
for i in range(71):
 for j in range(33):
    p2=pre[0][i]|pre[1][j];s2=suf[0][i]|suf[1][j]
    for k in range(26):
        p3=p2|pre[2][k];s3=s2|suf[2][k]
        for l in range(26):
            n=i+j+k+l
            if not 20<=n<=131:continue
            left=p3|pre[3][l];right=s3|suf[3][l]
            two=(left&right)|pct[i]|sct[i]
            three=(pct[i]&right)|(sct[i]&left)
            add=sum(v*((two&m1).bit_count()+(three&m2).bit_count()) for v,m1,m2 in masks)
            if best[n] is None or add<best[n][0]:best[n]=(add,(i,j,k,l))
calls=max(math.ceil(max(lengths)/W),math.ceil(sum(lengths)/W))
old=dict(min_ms=(b['prefill']+sum(weights[k]*v for k,v in base.items())+(1+calls)*(sum(b['dense'].values())-b['cache']))/273e6)
choices=[]
for threshold in range(20,85):
    value,cut=min(best[threshold:threshold+W])
    choices.append((value,threshold,cut))
value,t,cut=max(choices)
# Cross-check bitmap arithmetic with per-expert ordered positions at the minimizing cut and
# random totals. The literal implementation can use each stream on both sides, not just the longest.
starts=[min(track) for track in b['paths']]
def direct(cuts):
    gain=0
    for key,streams in pos.items():
        before=after=0
        for j,positions in streams.items():
            where=starts[j]+cuts[j]
            before=max(before,b['visits']([x for x in positions if x<where],W))
            after=max(after,b['visits']([x for x in positions if x>=where],W))
        gain+=weights[key]*max(0,before+after-base[key])
    return gain
assert direct(cut)==value
rng=random.Random(33)
for total in rng.sample(range(20,132),10):
    assert direct(best[total][1])==best[total][0]
if not observed:assert old['min_ms']+value/273e6>b['goal']
write_json(r/('cut-floor-wide-routes.json' if observed else 'cut-floor.json'),dict(route_source='observed 48-row verification' if observed else 'archived verification',width=W,required_non_eos_input_counts=lengths,previous_ms=old['min_ms'],minimum_ms=old['min_ms']+value/273e6,
    verified_literal_cuts=11,added_bytes=value,threshold=t,minimizing_prefix=cut,budget_ms=b['goal'],
    proof='Stop after the first wave at or beyond T true positions; its prefix size is T..T+47. Enumerate all four-stream prefix vectors in the interval. Every expert present on both sides needs independent visits. Long-stream positions separated by at least 48 need two visits even on a single side. Intersect visit bounds per expert with the earlier bound, minimize over cuts, then choose strongest universal T. Same two-rank route, weight and retention assumptions.'))
print(t,value,old['min_ms']+value/273e6)
