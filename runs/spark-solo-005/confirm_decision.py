import json, subprocess,sys
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
sel=read(r/'selection.json')
arm=sel['selected']
if not arm:sys.exit()
first=read(r/arm/'confirm/result.json')
runs=[first]
if min(first['pairs'])<=1<=max(first['pairs']):
 if not (r/arm/'historical/result.json').exists():subprocess.run([sys.executable,'-u',str(r/'service.py'),'historical',arm],check=True)
 runs.append(read(r/arm/'historical/result.json'))
rows=[x for run in runs for x in run['rows']]
refs={}
def valid(x):
 sig=(x['text'],x['usage'],x['finish_reason'],x['engine']['token_sha'])
 return refs.setdefault(x['id'],sig)==sig
quality=all(valid(x) for x in rows) and all(d['match'] for d in runs)
def score(xs):
 n=sum(x['usage']['completion_tokens'] for x in xs)
 return dict(tps=(n-len(xs))/sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in xs),e2e=n/sum(x['e2e_s'] for x in xs),mean_ttft_s=sum(x['ttft_s'] for x in xs)/len(xs),tokens=n,requests=len(xs))
scores={a:score([x for x in rows if x['arm']==a]) for a in ('A','B')}
ratio=scores['B']['tps']/scores['A']['tps']
kernel=read(r/arm/'diagnostic/audit/summary.json')
kernel_exact=all(set(widths)=={'1','2','3','4'} and all(len(set(z['layers']))==40 and z['different']==0 and z['checked']>0 for z in widths.values()) for widths in kernel.values()) and set(kernel)=={'head','worker'}
write_json(r/'decision.json',dict(selected=arm,qualified=quality and ratio>1 and sel['training'][arm]['score']['tps']>sel['base']['tps'] and kernel_exact,match=quality,kernel_exact=kernel_exact,scores=scores,ratio=ratio,pairs=[v for d in runs for v in d['pairs']],reached_120=scores['B']['tps']>=120))
