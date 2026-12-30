"""Lower-bound weight traffic at fixed verifier horizons with an optimistic cache across rounds."""
from itertools import accumulate
from pathlib import Path
import json,math
from spark_rsi.evolve import write_json
r=Path(__file__).parent
source=Path('runs/spark-code-018/prefix-budget.py')
env={'__file__':str(source)}
exec(compile(source.read_text().split('def cost(cut):')[0],str(source),'exec'),env)
steps,weight=env['steps'],env['weight']
bound=json.loads(Path('runs/spark-code-020/window-budget.json').read_text())
cal=json.loads(Path('runs/spark-code-020/bandwidth.json').read_text())
assert cal['head']['l2_bytes']==cal['worker']['l2_bytes']
target=bound['fivefold_ms']/1000
spec=273e9
result=[]
for case in bound['cases']:
    cuts=case['initial_prefix'];b=case['row_cap'];h=case['horizon']
    tail=[seq[n:] for seq,n in zip(steps,cuts)]
    # Each nonempty epoch contains a different true input position. Give that
    # epoch only the cost of its cheapest possible representative position.
    cum=[0]+list(accumulate(sorted(sum(map(weight,pos)) for seq in tail for pos in seq)))
    k_min=max(max(math.ceil(len(seq)/h) for seq in tail),math.ceil((len(cum)-1)/b))
    k_max=len(cum)-1
    logical={k:case['first_bytes']+max(case['tail_lower_bytes'],cum[k]) for k in range(k_min,k_max+1)}
    caches={}
    for capacity in (0,cal['head']['l2_bytes'],128*2**20):
        costs={k:max(0,v-(k+1)*capacity) for k,v in logical.items()}
        k=min(costs,key=costs.get);total=costs[k]
        caches[capacity]=dict(minimizing_tail_epochs=k,physical_bytes_lower=total,ms_at_273_gbs=1000*total/spec)
    # Even if all overlapping prompt weights are free, a weight unique to
    # prefill must still be available at least once. Only the zero-cut case
    # has the original beginning of every request here.
    mixed=None
    if not any(cuts):
        decode_weights=set().union(*(set().union(*seq) for seq in tail))
        only=sum(map(weight,env['preitems']-decode_weights))
        cache_bytes=128*2**20
        mixed=min(max(0,only-cache_bytes)+max(0,max(case['tail_lower_bytes'],cum[k])-k*cache_bytes)
                  for k in range(k_min,k_max+1))
    result.append(dict(ideal_mixed_128mib_physical_bytes_lower=mixed,cuts=cuts,horizon=h,row_cap=b,epochs=[k_min,k_max],cache=caches,
                       min_capacity_at_273_gbs_bytes=max(0,min((v-target*spec)/(k+1) for k,v in logical.items()))))
write_json(r/'cache-budget.json',dict(fivefold_ms=1000*target,per_rank=True,peak_gb_s=273,cases=result))
for c in result[:7]:print(c['horizon'],c['row_cap'],round(c['cache'][128*2**20]['ms_at_273_gbs'],2),round(c['min_capacity_at_273_gbs_bytes']/1e9,3))
