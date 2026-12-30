"""Bound duplicate logical bytes for every 2+2 grouping of these measured prompts."""
import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
out={}
for split in ('train','transfer'):
    trace=json.loads((r/split/'routes.json').read_text())
    joint=sum(sum(v['mask_bytes']) for v in trace)
    overheads={}; per_layer=[]
    for v in trace:
        costs={}
        for a in (3,5,9):
            b=15^a
            costs[a]=sum(n for m,n in enumerate(v['mask_bytes']) if m&a and m&b)
            overheads[a]=overheads.get(a,0)+costs[a]
        per_layer.append(min(costs.values()))
    out[split]=dict(joint_bytes=joint,extra_bytes_by_first_cohort_bitmask=overheads,
                    best_fixed_extra_bytes=min(overheads.values()),perfect_per_layer_extra_bytes=sum(per_layer),
                    original_fifo_extra_fraction=overheads[3]/joint,perfect_per_layer_extra_fraction=sum(per_layer)/joint)
write_json(r/'lower-bound.json',dict(cases=out,note='Offline bound on logical group-level uses of compressed weights. Permits hindsight rerouting of cohort membership per layer. Does not claim actual off-chip traffic, achievable online selection, or a physical time floor.'))
