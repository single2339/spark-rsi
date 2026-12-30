"""Bound how much missing overlap can be attributed to late host submission."""
import json
import sqlite3
from pathlib import Path
from statistics import median
from spark_rsi.evolve import write_json
r=Path(__file__).parent
known=json.loads((r/'summary.json').read_text())
out={}
for rank,meta in known.items():
    db=sqlite3.connect((r/'parallel'/(rank+'.sqlite')).resolve().as_uri()+'?mode=ro',uri=True)
    q='''select k.streamId,n.value,k.start,k.end,r.start,r.end,r.globalTid
         from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds n on n.id=k.shortName
         join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId=r.correlationId
         where k.deviceId=0 order by r.start'''
    all_rows=db.execute(q).fetchall()
    db.close()
    side=[v for v in all_rows if v[0]==meta['parallel_side_stream']]
    assert len(side)==8*meta['layers'] and len({v[6] for v in side})==1
    thread=side[0][6]
    markers=[v for v in all_rows if v[6]==thread and v[0]!=side[0][0] and v[1]==side[0][1]
             and side[0][4]<=v[4]]
    assert len(markers)>=meta['layers']
    main=markers[0][0]
    bjobs=[v for v in all_rows if v[0]==main and v[6]==thread]
    layers=[]
    for i in range(meta['layers']):
        start,last=side[8*i],side[8*i+7]
        b_expert=markers[i]
        assert last[5] < b_expert[4] and (i+1==meta['layers'] or b_expert[4]<side[8*(i+1)][4])
        b=[v for v in bjobs if last[5]<=v[4]<b_expert[4]]
        assert b
        layers.append(dict(count=len(b),submitted_before_a_finishes=sum(v[5]<=last[3] for v in b),
            first_launch_lead_ms=(last[3]-b[0][5])/1e6,
            first_kernel_start_minus_a_start_ms=(b[0][2]-start[2])/1e6))
    out[rank]=dict(layers_with_b_launch_before_a_finishes=sum(v['first_launch_lead_ms']>0 for v in layers),
                   median_first_launch_lead_ms=median(v['first_launch_lead_ms'] for v in layers),
                   submitted_before_a_finishes=sum(v['submitted_before_a_finishes'] for v in layers),
                   total_native_main_launches=sum(v['count'] for v in layers),layers=layers)
write_json(r/'enqueue.json',out)
