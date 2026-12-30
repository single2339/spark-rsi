import json
from pathlib import Path
from statistics import median
r=Path(__file__).parent
report={}
for rank in (0,1):
    record=json.loads((r/f'sample-{rank}.json').read_text())
    full=record['index_expert_bytes']
    weights={k:n/sum(full.values()) for k,n in full.items()}
    cases={}
    for name,parity in [('train',0),('holdout',1)]:
        ratios={}
        for k in full:
            rows=[x for x in record['rows'] if x['key'].endswith('|'+k) and x['layer']%2==parity]
            assert len(rows)==180
            ratios[k]={m:sum(x['tensor_bytes']*x[m]/x['sample_bytes'] for x in rows)/sum(x['tensor_bytes'] for x in rows) for m in ('plane_bytes','shuffle_zstd_bytes')}
            ratios[k]['raw']=1.
        cases[name]=ratios
    pick={k:min(cost,key=cost.get) for k,cost in cases['train'].items()}
    gpu=[json.loads(l) for l in (r/f'gpu-{rank}.jsonl').read_text().splitlines()]
    assert {x['kind'] for x in gpu}=={'tr','scale'}
    for x in gpu:x['median_restore_to_copy_time']=median(x['restore_ms'])/median(x['copy_ms'])
    report[str(rank)]=dict(index_bytes=full,cases=cases,selected=pick,estimated_heldout_total_saved_fraction=sum(weights[k]*(1-cases['holdout'][k][pick[k]]) for k in full),
        inventory_scale_fraction=weights['suh']+weights['svh'],gpu=gpu)
(r/'compression.json').write_text(json.dumps(report,indent=2)+'\n')
for k,d in report.items():print(k,d['selected'],d['estimated_heldout_total_saved_fraction'],[(x['kind'],x['median_restore_to_copy_time']) for x in d['gpu']])
