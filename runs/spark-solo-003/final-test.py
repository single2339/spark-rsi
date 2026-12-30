import json,subprocess,sys
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
if not (r/'last-feedback.json').exists():
    subprocess.run([sys.executable,'-u',str(r/'stop_or_extend.py')],check=True)
base=read(r/'solo-002/screen/result.json')['scores']['A']
scores={}
for f in r.glob('*/screen/result.json'):
    a=f.parent.parent.name
    if a=='solo-002': continue
    d=read(f)
    if d['match']:scores[a]=d['scores']['B']
winner=max(scores,key=lambda a:scores[a]['tps'])
write_json(r/'selection.json',dict(base=base,training=scores,selected=winner))
protocol=read(r/'protocol.json');n=len(protocol['independent'])
protocol['independent']+=read('runs/spark-solo-002/historical-protocol.json')['independent']
write_json(r/'final-protocol.json',protocol)
subprocess.run([sys.executable,'-u',str(r/'service.py'),'confirm',winner,'final-protocol.json'],check=True)
d=read(r/winner/'confirm/result.json')
def stats(rows):
 tokens=sum(x['usage']['completion_tokens'] for x in rows)
 return dict(tps=(tokens-len(rows))/sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in rows),e2e=tokens/sum(x['e2e_s'] for x in rows),mean_ttft_s=sum(x['ttft_s'] for x in rows)/len(rows),tokens=tokens,requests=len(rows),rounds=sum(x['speculative']['rounds'] for x in rows),drafted=sum(x['speculative']['drafted'] for x in rows),accepted=sum(x['speculative']['accepted'] for x in rows))
parts={}
for label,pred in [('unseen',lambda j:j<n),('historical',lambda j:j>=n)]:
 rows=[x for x in d['rows'] if pred(int(x['id']))]
 by={a:stats([x for x in rows if x['arm']==a]) for a in 'AB'}
 by['paired']=[stats([x for x in rows if x['rep']==i])['tps']/stats([x for x in rows if x['rep']==j])['tps'] for i,j in [(1,0),(2,3)]]
 by['ratio']=by['B']['tps']/by['A']['tps'];parts[label]=by
passed=d['match'] and scores[winner]['tps']>base['tps'] and all(v['ratio']>1 for v in parts.values())
write_json(r/'decision.json',dict(selected=winner,quality=d['match'],qualified=passed,reached_2x=passed and parts['unseen']['ratio']>=2,**parts))
print(read(r/'decision.json'),flush=True)
