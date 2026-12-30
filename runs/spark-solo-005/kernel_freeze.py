import json,subprocess,sys,time
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
while not (r/'final-health.json').exists():time.sleep(2)
primary=read(r/'decision.json')
write_json(r/'primary-decision.json',primary)
if primary['qualified']:sys.exit()
s=read(r/'selection.json')
times={}
for arm in ['solo-004',*s['training']]:
 src=r/'phases' if arm=='solo-004' else r/arm/'diagnostic/timings'
 times[arm]={k:next(row['round_clock_us'] for row in rows if 'round_clock_us' in row)['expert_gate_up'][0] for k,rows in read(src/'profile.json').items()}
winner=min(times,key=lambda arm:max(times[arm].values()))
if winner in ('solo-004',s['selected']) or s['training'][winner]['score']['tps']<=s['base']['tps'] or not all(times[winner][k]<times['solo-004'][k] for k in times[winner]):sys.exit()
aud=read(r/winner/'diagnostic/audit/summary.json')
assert all(all(x['different']==0 and len(set(x['layers']))==40 for x in widths.values()) and set(widths)=={'1','2','3','4'} for widths in aud.values())
cfg=read('domains/spark/engine-config.json')
msg=f"""You are the RSI controller. Completed on-device gate/up timings microseconds per target verify round on identical development prompts: {times}. HTTP development scores { {a:x['score']['tps'] for a,x in s['training'].items()} }, baseline {s['base']['tps']}. All outputs and the gate-up fp16 tensor matched for all three builds on two ranks. The development HTTP winner {s['selected']} already had its own sealed confirmation. Its independent measurements are unavailable for this proposal. The fastest target kernel is {winner}. Choose either FREEZE_KERNEL to test that distinct build on a different untouched 8-prompt panel or STOP if no evidence warrants it. Never declare deployment without an independent gain. No new changes after this test. Return JSON decision, rationale."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=340,chat_template_kwargs={'thinking':False})
write_json(r/'kernel-proposal-input.json',body)
with pair_lock(),bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:resp=json.load(f)
write_json(r/'kernel-proposal-response.json',resp)
p=json.loads(resp['choices'][0]['message']['content'].strip().strip(chr(96)).removeprefix('json').strip())
assert p['decision'] in ('FREEZE_KERNEL','STOP')
write_json(r/'kernel-selection.json',dict(selected=winner,proposal=p,timing=times))
if p['decision']=='STOP':sys.exit()
def measure(action):
 subprocess.run([sys.executable,'-u',str(r/'service.py'),action,winner,'kernel-protocol.json'],check=True)
 return read(r/winner/action/'result.json')
runs=[measure('kernel-confirm')]
if min(runs[0]['pairs'])<=1<=max(runs[0]['pairs']):runs.append(measure('kernel-repeat'))
xs=[x for run in runs for x in run['rows']]
refs={}
def matches(x):
 key=x['id'];sig=(x['text'],x['usage'],x['engine']['token_sha'],x['finish_reason'])
 return refs.setdefault(key,sig)==sig
quality=all(matches(x) for x in xs) and all(d['match'] for d in runs)
def score(rows):
 n=sum(x['usage']['completion_tokens'] for x in rows)
 return dict(tps=(n-len(rows))/sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in rows),e2e=n/sum(x['e2e_s'] for x in rows),mean_ttft_s=sum(x['ttft_s'] for x in rows)/len(rows),tokens=n,requests=len(rows))
scores={a:score([x for x in xs if x['arm']==a]) for a in ('A','B')}
ratio=scores['B']['tps']/scores['A']['tps'];d=dict(selected=winner,scores=scores,ratio=ratio,pairs=[p for d in runs for p in d['pairs']],qualified=quality and ratio>1,match=quality,kernel_exact=True,reached_120=scores['B']['tps']>=120)
write_json(r/'kernel-decision.json',d);print(d,flush=True)
if d['qualified']:
 write_json(r/'decision.json',d)
 subprocess.run([sys.executable,str(r/'release.py')],check=True)
active=read(r/'release-decision.json')['active']
subprocess.run([sys.executable,str(r/'health.py'),'runs/spark-'+active+'/release'],check=True)
