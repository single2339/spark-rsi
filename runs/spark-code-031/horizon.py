"""Bound full-weight traffic for perfect draft horizons, using captured real prefix routes."""
import json, math, runpy
from collections import defaultdict
from itertools import accumulate
from pathlib import Path
from spark_rsi.evolve import write_json

r=Path(__file__).parent
old=runpy.run_path(str(r.with_name('spark-code-030')/'expert-budget.py'))
sizes=old['sizes']
requests=json.loads((old['root']/'protocol.json').read_text())['requests']
replies={x['name']: x['reply'] for x in old['data']['head'] if 'reply' in x}
true_tokens=[q['prompt']+replies[q['name']] for q in requests]
paths=[{} for q in requests]
for rows,layers in old['rounds']:
    valid={}
    for j,(slot,pos,token) in enumerate(rows):
        valid[slot]=valid.get(slot,True) and pos<len(true_tokens[slot]) and true_tokens[slot][pos]==token
        if valid[slot]:
            route=frozenset((l,expert) for l in range(len(sizes)) for expert in layers[l][j])
            assert paths[slot].setdefault(pos,route)==route
positions=defaultdict(lambda:defaultdict(list))
row_bytes=[];lengths=[]
for slot,path in enumerate(paths):
    ordered=sorted(path)
    assert ordered==list(range(ordered[0],ordered[-1]+1))
    lengths.append(len(ordered)-1)
    for pos in ordered[1:]:
        row_bytes.append(sum(sizes[l][e] for l,e in path[pos]))
        for key in path[pos]:positions[key][slot].append(pos)
row_prefix=[0,*accumulate(sorted(row_bytes))]
prefill_gb=json.loads((r.with_name('spark-code-009')/'replay/summary.json').read_text())['prefill_GB']
cache=128*2**20
target=json.loads((r.with_name('spark-code-029')/'next-reviewed.json').read_text())['training_budget_ms']
def min_visits(p,span):
    calls=0;miss=-1
    for pos in p:
        if pos>=miss:
            calls+=1;miss=pos+span
    return calls
def estimate(span):
    max_rows=min(20,len(paths)*span)
    min_calls=max(math.ceil(max(lengths)/span), math.ceil(len(row_bytes)/max_rows))
    # Each distinct weight must appear in enough calls to cover its most separated stream
    # and the total number of its rows across streams. Each nonempty call also covers a distinct row.
    logical=sum(sizes[l][e]*max(max(min_visits(ps,span) for ps in streams.values()),
                                math.ceil(sum(map(len,streams.values()))/max_rows))
                for (l,e),streams in positions.items())
    traffic=min(max(logical,row_prefix[k])-k*cache for k in range(min_calls,len(row_bytes)+1))
    ms=(max(0,traffic)+prefill_gb*1e9-cache)/273e6
    return dict(max_positions_per_stream=span,min_nonempty_target_calls=min_calls,decode_GB=traffic/1e9,
                separate_prefill_and_decode_ms=ms,remaining_fivefold_ms=target-ms)
table=[estimate(h) for h in [2,3,4,5,6,7,8,9,10,12,16,20]]
assert abs(table[0]['decode_GB']*1e9-json.loads((r.with_name('spark-code-030')/'one-token-bound.json').read_text())['conditional_bytes_lower_bound_per_rank'])<1
write_json(r/'horizon.json',dict(tail_lengths=lengths,prefill_GB=prefill_gb,goal_ms=target,cache_credit_bytes_per_wave=cache,
    assumptions='Same recorded true routes and current full compressed weight reads. Each stream gets its first verified position free. The entire prefill precedes all target calls. At most 20 total rows per call. Give each phase/call 128 MiB free residency per rank. Perfect causal drafts, peak 273 GB/s without contention; all other costs zero. Separated-position count is a lower bound, not a schedule or measured time. Valid only for these assumptions.',bounds=table))
print([(a['max_positions_per_stream'],round(a['separate_prefill_and_decode_ms'],1),round(a['remaining_fivefold_ms'],1)) for a in table])
