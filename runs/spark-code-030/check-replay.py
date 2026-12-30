import json
from statistics import mean
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
summary={}
for workload in ('train','transfer'):
    summary[workload]={}
    for role in ('head','worker'):
        samples=json.loads((r/f'{role}-{workload}.json').read_text())
        assert len(samples)==18
        paired=[]
        for i in range(2,18,2):
            a,b=sorted(samples[i:i+2],key=lambda x:x['compact'])
            assert not a['compact'] and b['compact'] and a['checked']==b['checked']>0
            assert 0<b['aio_reads']<=a['aio_reads'] and b['read_bytes']>0 and a['read_bytes']>0
            paired.append((a,b))
        means=[{k:mean(x[j][k] for x in paired) for k in ('ns','aio_reads','read_bytes','checked')} for j in range(2)]
        summary[workload][role]=dict(native=means[0],compact=means[1],paired_saved_ms=[(a['ns']-b['ns'])/1e6 for a,b in paired],speedup=means[0]['ns']/means[1]['ns'])
print(summary)
write_json(r/'replay-result.json',summary)
