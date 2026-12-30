import sys,json,subprocess
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
initial=read(r/'decision.json')
if initial['qualified']:sys.exit(0)
s=read(r/'selection.json')
eligible=[a for a in s['training'] if a!=s['selected'] and s['training'][a]>s['incumbent']]
if not eligible:sys.exit(0)
arm=max(eligible,key=s['training'].get)
subprocess.run([sys.executable,'-u',str(r/'service.py'),'confirm',arm,'fallback-protocol.json'],check=True)
d=read(r/arm/'confirm/result.json');a,b=(d['scores'][k] for k in 'AB')
ratio=b['tps']/a['tps']
write_json(r/'fallback-decision.json',dict(candidate=arm,development_ratio=s['training'][arm]/s['incumbent'],independent_ratio=ratio,paired_ratios=d['pairs'],baseline=a,candidate_scores=b,quality=d['match'],qualified=d['match'] and ratio>1,reached_2x=d['match'] and ratio>=2 and s['training'][arm]>=2*s['incumbent']))
