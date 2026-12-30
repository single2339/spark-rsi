"""Optimistic verifier weight budget for the proposed single-token draft."""
import collections,json,math,runpy
from itertools import accumulate
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
old=runpy.run_path(str(r/'expert-budget.py'))
sizes,rounds=old['sizes'],old['rounds']
read=lambda p:json.loads(Path(p).read_text())
queries=read(old['root']/'protocol.json')['requests']
replies={x['name']:x['reply'] for x in old['data']['head'] if 'reply' in x}
sequences=[q['prompt']+replies[q['name']] for q in queries]
paths=[{} for q in queries]
for rows,layers in rounds:
    good={}
    for j,(slot,pos,tok) in enumerate(rows):
        good[slot]=good.get(slot,True) and pos<len(sequences[slot]) and sequences[slot][pos]==tok
        if good[slot]:
            ids=frozenset((l,k) for l in range(40) for k in layers[l][j])
            assert paths[slot].setdefault(pos,ids)==ids
by_key=collections.defaultdict(lambda:collections.defaultdict(list));row_bytes=[];lengths=[]
for s,path in enumerate(paths):
    ordered=sorted(path)
    assert ordered==list(range(ordered[0],ordered[-1]+1))
    # Give the verifier its first observed input position free in every stream.
    lengths.append(len(ordered)-1)
    for p in ordered[1:]:
        row_bytes.append(sum(sizes[l][k] for l,k in path[p]))
        for key in path[p]:by_key[key][s].append(p)
def separated(positions):
    needed=0;nextpos=-1
    for p in positions:
        if p>=nextpos:
            needed+=1;nextpos=p+2
    return needed
logical=sum(sizes[l][e]*max(max(separated(ps) for ps in by_slot.values()),math.ceil(sum(map(len,by_slot.values()))/8))
            for (l,e),by_slot in by_key.items())
row_min=[0,*accumulate(sorted(row_bytes))]
min_calls=max(math.ceil(max(lengths)/2), math.ceil(len(row_bytes)/8))
cache=128*2**20
costs={k:max(0,max(logical,row_min[k])-k*cache) for k in range(min_calls,len(row_bytes)+1)}
need=min(costs.values())
observed=read(r.with_name('spark-code-029')/'row-comparison.json')['train']['parent']['rounds']
budget=read(r.with_name('spark-code-029')/'next-reviewed.json')['training_budget_ms']
result=dict(tail_rows=lengths,free_first_row_per_request=True,at_most_verified_rows_per_stream_per_call=2,
            min_target_calls=min_calls,observed_023_calls=observed,logical_bytes_lower_bound_per_rank=logical,
            credited_cache_per_call=cache,conditional_bytes_lower_bound_per_rank=need,ms_at_273GBs=need/273e6,
            fivefold_budget_ms=budget,comparison='Older capture, same training prompts. Assumes same true-prefix routes and complete native compressed expert matrices. Perfect draft at zero cost, up to two verified positions per stream per target call. Prefill, draft, non-expert work and interconnect all free. Up to 128 MiB free weight residency at each wave.')
write_json(r/'one-token-bound.json',result);print(result)
