"""Find archived code candidates with complete positive paired evidence against 008."""
from pathlib import Path
import json
from spark_rsi.evolve import gate,write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
inc=read('runs/spark-code-008/build/builds.json')['candidate']
results=[]
for out in sorted(Path('runs').glob('spark-code-*/api')):
    if out.parent==r:continue
    manifest=out/'build-manifest.json'
    if not manifest.is_file() or read(manifest).get('parent')!=inc:continue
    if not (out/'final-health.json').is_file() or read(out/'engine-transaction.json')['phase']!='restored':continue
    stages={}
    for name in ('train','validation','test'):
        split=out/name
        a=sorted(split.glob('*-baseline.json'))
        b=sorted(split.glob('*-candidate.json'))
        if not (split/'decision.json').exists() or not a or len(a)!=len(b):break
        assert [f.name.split('-')[0] for f in a]==[f.name.split('-')[0] for f in b]
        d=gate(list(map(read,a)),list(map(read,b)),0,require_token_sha=True,use_mean_gain=True)
        stages[name]={k:d[k] for k in ('accept','mean_gain','reason') if k in d}
        if not d['accept']:break
    results.append(dict(run=out.parent.name,stages=stages,complete=stages.get('test',{}).get('accept',False)))
write_json(r/'historical-review.json',results)
print([x for x in results if x['complete']])
