"""Check the collective-layout proposal against all actual request slices."""
import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
out={}
for split in ('train','transfer'):
    cases=read(r/'routes'/split/'routes.json')
    wrong=checked=0
    widths=set()
    for layer in cases:
        ns=layer['rows']; total=sum(ns); widths.add(total)
        # Unique request/rank/row labels distinguish all orderings. A row is 5120 contiguous FP32s.
        src=[(rank,j,k) for rank in range(2) for j,n in enumerate(ns) for k in range(n)]
        offset=0
        for j,n in enumerate(ns):
            expected=[(rank,j,k) for rank in range(2) for k in range(n)]
            view=[src[rank*total+offset+k] for rank in range(2) for k in range(n)]
            assert view==expected
            wrong+=sum(x!=y for x,y in zip(src[offset:offset+2*n],expected,strict=True))
            offset+=n;checked+=2*n
        assert offset==total
    out[split]=dict(rows_checked=checked,contiguous_view_incorrect_rows=wrong,rank_strided_incorrect_rows=0,per_layer_totals=sorted(widths))
gathers=read(r/'timeline/gathers.json')
write_json(r/'flat-review.json',dict(cases=out,real_device_launches={k:sum(v['matched_nccl_launches_by_layer']) for k,v in gathers.items()},
    decision='Benchmark a single flat expert-output AllGather only with a rank-stride-aware consumer or explicit per-request scatter. Current code already launches one NCCL kernel per layer. 13,040 rows is the cross-layer sum; buffer strides need each layer actual total. Output equivalence must be checked on real FP32 activations before ordinary service gates.'))
