"""A lower bound on intervening distinct expert bytes before cross-round tile reuse."""
from pathlib import Path
import json
from spark_rsi.evolve import write_json
def read(p):return json.loads(Path(p).read_text())
p=Path(__file__).parent
by=read('runs/spark-code-011/full/measure/counters.json')
physical=read('runs/spark-code-011/cache-bound.json')
data=read('runs/spark-code-008/route-identity/measure/profile.json')
rows=[x for x in data['head'] if 'reply' in x]
assert len(rows)==4
count=sum(len(x['reply']) for x in rows)
out={}
for role,raw in by.items():
    c=physical[role];totals={}
    assert len(raw['samples'])==13*40*2
    for record in raw['samples']:
        key=record['round'],record['layer']
        totals[key]=totals.get(key,0)+record['logical']
    assert all(sum(totals[i,l] for l in range(40))==c['round_unique_bytes'][i-1] for i in range(1,14))
    # A tile revisited in the same layer in a later round passes all other 39 layers.
    # Each of those layers contributes a disjoint set of distinct compressed weights.
    gaps=[sum(totals[i,k] for k in range(l+1,40))+sum(totals[i+1,k] for k in range(l)) for i in range(1,13) for l in range(40)]
    out[role]=dict(rounds=13,min_intervening_distinct_bytes=min(gaps),layer_boundaries=len(gaps),physical_l2_bytes=c['device']['l2_bytes'],max_cross_round_reuse_fraction=c['max_saved_fraction'],sysmem_to_l2_counter_bytes_per_output_token=raw['total_fill']/count,tokens=count)
write_json(p/'retention.json',dict(ranks=out,apply_to='Original 13-round training trace, in-order layer traversal, distinct layer weights, existing representation and GPU L2 capacity; not a bound on altered execution order or another memory design.'))
print(out)
