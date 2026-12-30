import json,sys,subprocess
from pathlib import Path
from spark_rsi import bench
from spark_rsi.evolve import write_json
from spark_rsi.engine_code import pair_lock,compile_patch
from package import make,r
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
variants={'SHAPE':'Specialize fused gate/up kernel for K=5120,N=1152,SK=4, one member tile, 1-4 rows. Keep the original 3 weight stages and full reduction layout.','THIN3':'Specialized shape plus four-row FP32 reduction instead of 8: only materialize the possible rows, omit the second row group and input fragment. Keep the original 3-stage weight pipeline.','THIN2':'Same exact four-row reduction with a 2-stage weight-copy ring to reduce shared memory and test occupancy.','THIN4STAGE':'Same exact four-row reduction with a 4-stage weight-copy ring to increase global memory lookahead at higher shared-memory cost.'}
base=read(r/'solo-004/screen/result.json')
ph=read(r/'phases/profile.json')
for x in (x for x in ph['head'] if 'token_sha' in x):
 ref=base['rows'][int(x['name'])]
 assert x['token_sha']==ref['engine']['token_sha'] and x['tokens']==ref['usage']['completion_tokens'] and x['reason']=='stop'
clocks={rank:{k:v[0] for k,v in next(row['round_clock_us'] for row in entries if 'round_clock_us' in row).items() if k.startswith('expert')} for rank,entries in ph.items()}
assert all(max(c,key=c.get)=='expert_gate_up' for c in clocks.values())
history={}
def propose(j):
 choices={k:v for k,v in variants.items() if k not in history}
 if j>=3:choices['FREEZE']='Freeze best screened candidate; stop search.'
 msg=f"""RSI code proposer, TensorFold on two GB10s. Single-request Chinese, same model and greedy verifier. Baseline {base['scores']}. Fresh target GPU numbers in microseconds per rank per verify round, 228 rounds: {clocks}. Must change the dominant CUDA kernel itself. Original 16-row member-tile kernel uses 3-stage cp.async, 4 warps, four K splits and warp-order FP32 sums. Live verify windows usually 1-4 rows total; each expert has at most one routed slot per row, so at most four actual rows. Fixed-width narrow kernel dispatch only on supported shapes and codebook; baseline fallback elsewhere. Training outcomes of previous rounds: {history}. Choose next code mutation from {choices}. Select only on current evidence. Independent prompts/results unavailable. Return JSON candidate, hypothesis, risk. No markdown."""
 body=dict(model=cfg['model'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=400,chat_template_kwargs={'thinking':False})
 write_json(r/f'round-{j}-input.json',body)
 with pair_lock(),bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:resp=json.load(f)
 write_json(r/f'round-{j}-response.json',resp)
 p=json.loads(resp['choices'][0]['message']['content'].strip().strip(chr(96)).removeprefix('json').strip());assert p['candidate'] in choices
 write_json(r/f'round-{j}.json',p);return p
for j in (1,2,3):
 p=read(r/f'round-{j}.json') if (r/f'round-{j}.json').exists() else propose(j)
 arm=p['candidate'];print(j,arm,flush=True)
 if arm=='FREEZE':break
 d=r/arm if (r/arm/'candidate.patch').exists() else make(arm,p)
 if not (d/'build/builds.json').exists():compile_patch(cfg,d,d/'build')
 if not (d/'screen/result.json').exists():subprocess.run([sys.executable,'-u',str(r/'service.py'),'screen',arm],check=True)
 data=read(d/'screen/result.json')
 history[arm]=dict(score=data['scores']['B'],quality=data['match'],rank_dispatch=read(d/'screen/execution.json'))
 assert all(history[arm]['rank_dispatch'].values())
# Freeze before opening the new test. Report a negative confirmation even if dev has no winner.
valid=[a for a,x in history.items() if x['quality']]
if not valid:raise ValueError('No quality-equivalent candidate')
arm=max(valid,key=lambda a:history[a]['score']['tps'])
write_json(r/'selection.json',dict(selected=arm,training=history,base=base['scores']['A']))
if not (r/arm/'confirm/result.json').exists():subprocess.run([sys.executable,'-u',str(r/'service.py'),'confirm',arm],check=True)
