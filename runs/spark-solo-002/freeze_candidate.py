import json,sys,subprocess
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
base=read(r/'035/screen/result.json')['scores']['A']['tps']
valid={}
for arm in ('COST_TABLE','SMALL_PADDED','TARGET_GRAPH'):
    f=r/arm/'screen/result.json'
    if f.exists():
        d=read(f)
        if d['match']:valid[arm]=d['scores']['B']['tps']
best=max(valid,key=valid.get)
write_json(r/'selection.json',dict(incumbent=base,training=valid,selected=best))
subprocess.run([sys.executable,'-u',str(r/'service.py'),'confirm',best],check=True)
d=read(r/best/'confirm/result.json')
a,b=(d['scores'][i] for i in 'AB')
ratio=b['tps']/a['tps']
write_json(r/'decision.json',dict(candidate=best,development_ratio=valid[best]/base,independent_ratio=ratio,paired_ratios=d['pairs'],baseline=a,candidate_scores=b,quality=d['match'],qualified=valid[best]>base and d['match'] and ratio>1,reached_2x=d['match'] and ratio>=2 and valid[best]>=2*base))
