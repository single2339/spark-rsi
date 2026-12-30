"""Count CUDA launches submitted by the host for each four-request expert gather."""
import json
import sqlite3
from collections import Counter
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
meta=json.loads((r/'summary.json').read_text())
out={}
for rank in ('head','worker'):
    db=sqlite3.connect((r/'serial'/(rank+'.sqlite')).resolve().as_uri()+'?mode=ro',uri=True)
    sql='''SELECT k.streamId,n.value,r.start,r.end,k.start,k.end,r.globalTid
           FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON n.id=k.shortName
           JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=k.correlationId ORDER BY r.start'''
    all_rows=db.execute(sql).fetchall(); db.close()
    seq=meta[rank]['sequence']
    layers=meta[rank]['layers']
    main=next(x[0] for x in all_rows if x[1]==seq[0])
    local=[x for x in all_rows if x[0]==main]
    names=[x[1] for x in local]
    pos=[i+7 for i in range(len(local)-7) if names[i:i+8]==seq]
    assert len(pos)==2*layers
    counts=[]; other=Counter(); kernel_ms=0.0
    for i in pos[1::2]:
        next_compute=next(x for x in local[i+1:] if 'nccl' not in x[1].lower())
        lo,hi=local[i][3],next_compute[2]
        interval=[x for x in all_rows if lo<=x[2]<hi and x[6]==local[i][6]]
        comm=[x for x in interval if 'nccl' in x[1].lower()]
        counts.append(len(comm))
        kernel_ms+=sum(x[5]-x[4] for x in comm)/1e6
        other.update(x[1] for x in interval)
    out[rank]=dict(layers=layers,matched_nccl_launches_by_layer=counts,names=dict(other),kernel_ms=kernel_ms,
                   note='CPU launch of the last local expert kernel to the launch of the next non-NCCL original-stream kernel, same launch thread. Counts actual GPU kernels attributed to NCCL rather than assuming one GPU launch per source-level NCCL API call.')
write_json(r/'gathers.json',out)
print([(k,Counter(v['matched_nccl_launches_by_layer']),v['names']) for k,v in out.items()])
