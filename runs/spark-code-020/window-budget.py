"""Bound unique compressed expert weight accesses for any capped, exact linear verifier."""
import json
from collections import defaultdict
from pathlib import Path

r=Path(__file__).parent
# Reuse the dual-rank route decoder and the exact byte sizes of each local expert.
source=Path('runs/spark-code-018/prefix-budget.py')
common=source.read_text().split('# For each expert the second group')[0]
ctx={'__file__':str(source)}
exec(compile(common,str(source),'exec'),ctx)
steps,preitems,weight=ctx['steps'],ctx['preitems'],ctx['weight']
target_ms=json.loads(Path('runs/spark-code-006/budget/production.json').read_text())['full_median']*200
cuts=json.loads(Path('runs/spark-code-018/prefix-budget.json').read_text())['best_fit_512']['prefix_lengths']
def analyze(skip,horizon,max_rows):
    initial=preitems.copy()
    positions=defaultdict(lambda:[[] for _ in steps])
    for i,seq in enumerate(steps):
        for t,items in enumerate(seq):
            if t<skip[i]:
                initial.update(items)
            else:
                for w in items:positions[w][i].append(t)
    first=sum(map(weight,initial))
    lower=0
    owners={}
    for w,streams in positions.items():
        bound=(sum(map(len,streams))+max_rows-1)//max_rows
        hits_by_lane=[]
        for lane,hits in enumerate(streams):
            # Each verifier round can cover only one contiguous interval of at most horizon true positions per lane.
            n=0
            until=-1
            for t in hits:
                if t>until:n+=1;until=t+horizon-1
            bound=max(n,bound)
            hits_by_lane.append((n,len(hits),-lane))
        owners[w]=-max(hits_by_lane)[2]
        lower+=bound*weight(w)
    # Disjoint expert ownership lets a per-stream segmentation DP charge several experts
    # for a shared cut, instead of giving each expert its own ideal cut positions.
    dp_bound=0
    for lane,start in enumerate(skip):
        use=[{w for w in token if owners[w]==lane} for token in steps[lane][start:]]
        costs=[0]+[float('inf')]*len(use)
        for left in range(len(use)):
            seen=set();cost=0
            for right in range(left,min(len(use),left+horizon,left+max_rows)):
                add=use[right]-seen;cost+=sum(map(weight,add));seen.update(add)
                costs[right+1]=min(costs[right+1],costs[left]+cost)
        dp_bound+=costs[-1]
    independent_bound=lower
    lower=max(independent_bound,dp_bound)
    # Construct a feasible ideal scheduler, distributing slots round robin. Count joint unions directly.
    at=skip.copy(); actual=0;rounds=0
    while any(pos<len(seq) for pos,seq in zip(at,steps)):
        lengths=[0]*len(steps)
        for _ in range(horizon):
            for i in range(len(steps)):
                if sum(lengths)<max_rows and at[i]+lengths[i]<len(steps[i]):
                    lengths[i]+=1
        items=set()
        for i,k in enumerate(lengths):
            for use in steps[i][at[i]:at[i]+k]:items.update(use)
            at[i]+=k
        assert items
        rounds+=1;actual+=sum(map(weight,items))
    assert lower<=actual
    return dict(first_bytes=first,tail_independent_lower_bytes=independent_bound,tail_owned_dp_lower_bytes=dp_bound,tail_lower_bytes=lower,tail_constructed_bytes=actual,constructed_rounds=rounds,
                total_lower_bytes=first+lower,total_constructed_bytes=first+actual,
                logical_gb_s_needed=(first+lower)/1e6/target_ms)
cases=[]
for skip in ([0]*4,cuts):
    for h,b in [(1,4),(6,16),(6,20),(9,20),(16,32),(32,64),(128,512)]:
        cases.append(dict(initial_prefix=skip,horizon=h,row_cap=b,**analyze(skip,h,b)))
assert cases[6]['first_bytes']+cases[6]['tail_lower_bytes']==ctx['cost']([0]*4)[0]+ctx['cost']([0]*4)[1]
(r/'window-budget.json').write_text(json.dumps(dict(fivefold_ms=target_ms,cases=cases),indent=2)+'\n')
for c in cases:print(c['initial_prefix'][0],c['horizon'],c['row_cap'],*[round(c[k]/1e9,2) for k in ['first_bytes','total_lower_bytes','total_constructed_bytes']],round(c['logical_gb_s_needed'],1))
