"""Optimistic cost of an always-right autoregressive shallow draft, using exact per-token TP2 route records."""
import base64,functools,itertools,json,runpy,struct
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
old=Path('runs/spark-code-040')
quality=read(old/'prefix/quality.json');assert quality['rank_agreement']
lines=[json.loads(l) for l in (old/'prefix/capture/head.log').read_text().splitlines() if l.startswith('{')]
picks={(v['prefix_group'],v['layer'],v['request']):list(struct.iter_unpack('<7i',base64.b64decode(v['picks']))) for v in lines if 'prefix_group'in v}
sizes=runpy.run_path('runs/spark-code-030/expert-budget.py')['sizes']
cost_masks={}
for layer,v in sizes.items():
    for e,size in enumerate(v):cost_masks[size]=cost_masks.get(size,0)|(1<<(385*layer+e))
def cost(bits):return sum(size*(mask&bits).bit_count() for size,mask in cost_masks.items())
credit=128<<20;out={}
for g,name,ref in [(2,'independent034','runs/spark-code-034/joint/independent/result.json'),(4,'independent039',old/'joint/independent/result.json')]:
    masks=read(ref)['ranks']['head']['masks']
    shadow=read(old/'scan/result.json')['ranks']['head'][name]['joint']
    budget=read(old/'prefix/frontier.json')['cases'][name]['budget_ms']
    lengths=tuple(len(picks[g,0,j]) for j in range(4));assert all(lengths)
    result={}
    for depth in (0,1,2,4,8,16,24,32):
        low=sum(masks[str(l)][0]<<(385*l) for l in range(depth))
        deep=sum((masks[str(l)][0]|masks[str(l)][1])<<(385*l) for l in range(depth,40))
        fixed=cost(deep)+shadow['partial_dense_and_vocab_bytes']
        bits=[[sum(sum(1<<(385*l+e) for e in picks[g,l,j][t]) for l in range(depth)) for t in range(n)] for j,n in enumerate(lengths)]
        @functools.lru_cache(None)
        def launch(selection):
            active=0
            for j,t in enumerate(selection):
                if t>=0:active|=bits[j][t]
            return cost(active)
        @functools.lru_cache(None)
        def dp(state):
            if state==lengths:return 0,0
            raw=charged=None
            rem=[j for j,v in enumerate(state) if v<lengths[j]]
            for n in range(1,len(rem)+1):
                for ids in itertools.combinations(rem,n):
                    after=list(state);key=[-1]*4
                    for j in ids:key[j]=state[j];after[j]+=1
                    b=launch(tuple(key));rr,cc=dp(tuple(after))
                    rr+=b;cc+=max(0,b-credit)
                    raw=rr if raw is None else min(raw,rr);charged=cc if charged is None else min(charged,cc)
            return raw,charged
        raw,charged=dp((0,0,0,0)) if depth else (0,0)
        total=fixed+cost(low)+raw
        if not depth:assert total==shadow['total_bytes']
        best=max(0,fixed-credit)+max(0,cost(low)-credit)+charged
        result[str(depth)]=dict(bytes_no_cache=total,optimistic_charged_bytes=best,
             peak_ms=best/273e6,over_budget=(best/273e6>budget),state_count=dp.cache_info().currsize)
    out[name]=dict(fivefold_ms=budget,lengths=lengths,depths=result)
write_json(r/'budget.json',dict(scope='Give the shallow drafter perfect predictions. Process all true prompt rows through D layers once, then one token per participating stream per causal shallow wave, memoizing every shallow state. Run all remaining 40-D layers over all prompt/future rows once. Independent DP minima for logical reads and for free 128 MiB per wave. Charge only expert trellis bytes plus the five dense/vocab families once. Ignore extra shallow vocabulary calls, all other kernels, compute, transfer and communication. Frozen routes from previous exact target replay. DP may freely choose any nonempty subset of active FIFO streams. Not a general lower bound for architectures with separate drafters or missing layers.',cases=out))
