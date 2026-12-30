from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
zero={}
for split in ('train','transfer'):
    d=read(r/'zero'/split/'result.json')
    for role,s in d['ranks'].items():
        x=s['projections']['down']
        assert x['count'] and x['nonfinite']==x['z16']==x['z128']==0
        zero.setdefault(split,{})[role]=x
bounds={x['max_positions_per_stream']:x for x in read(r/'horizon.json')['bounds']}
assert bounds[9]['remaining_fivefold_ms']<0<bounds[20]['remaining_fivefold_ms']
write_json(r/'next-reviewed.json',dict(down_zero_test='Reject skip of exactly-zero post-FWHT down tiles on measured rows.',observed=zero,
    fivefold='Arithmetic correction to the raw proposer. At width 20 the optimistic bound leaves 9.6 ms available; at the currently supported width 9 it exceeds budget by 56.0 ms.',
    next_training_evidence=dict(fixed_train_gain=read(r/'clock/train/result.json')['paired_mean'],service_train_gain=read(r/'api/train/decision.json')['mean_gain']),
    staggered=read(r/'stagger/result.json')['results'],
    resolution='Controlled 3+1 and 2+2 training also saved one wave; gains averaged +0.20% and +1.80%. These shapes alone do not reproduce the service regression or justify a full-group-only switch. Retain incumbent 023.'))
