import json,subprocess,sys
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock,compile_patch
from spark_rsi.evolve import write_json
r=Path(__file__).parent
sys.path.insert(0,str(r.parent))
from source import sources,meta,base,patch,replace,sha,up
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
clocks={}
for name,path in [('solo-003',r.parent/'phases'),('EXPERT_FIRST',r.parent/'EXPERT_FIRST/phases')]:
 clocks[name]={rank:{k:tm[0] for k,tm in next(x['round_clock_us'] for x in xs if 'round_clock_us' in x).items() if isinstance(tm,list) and not k.startswith('L')} for rank,xs in read(path/'profile.json').items()}
msg=f"""You are the RSI TensorFold patch proposer. Fresh two-rank training clocks in microseconds per target verification round: {clocks}. Same three dev prompts, 228 rounds each. Source patch EXPERT_FIRST moved shared gate/up before router weights in the existing 8 MiB L2 prefetch budget at narrow target windows. Single request development measured 57.448 vs 57.453 t/s, exact answers. Choose a final discriminating experiment or STOP. Candidate options BUDGET12 or BUDGET16 increase ONLY that narrow-target prefetch call's budget from 8 MiB to 12 or 16 MiB (same ordering, same target arithmetic) to see if the router can be prefetched too; bandwidth contention could harm. No holdout scores available. Return JSON candidate, hypothesis and falsifier. Only choose STOP if no fresh evidence warrants a run. No markdown."""
body=dict(model=cfg['model'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=380,chat_template_kwargs={'thinking':False})
write_json(r/'model-input.json',body)
with pair_lock():
 bench.preflight(cfg)
 with bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:resp=json.load(f)
write_json(r/'model-response.json',resp)
p=json.loads(resp['choices'][0]['message']['content'].strip().strip(chr(96)).removeprefix('json').strip())
arm=p['candidate'];assert arm in ('BUDGET12','BUDGET16','STOP')
write_json(r/'proposal.json',p); print(arm,flush=True)
if arm=='STOP':sys.exit()
orig,parent=sources()
n='zig/src/families/dsv41/round.zig'
orig[n]=parent[n]=(up/n).read_text()
anchor=(r.parent/'EXPERT_FIRST/increment.patch').read_text()
import tempfile
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);file=root/n;file.parent.mkdir(parents=True);file.write_text(parent[n])
 subprocess.run(['git','apply','-'],cwd=root,input=anchor.encode(),check=True)
 parent[n]=file.read_text()
assert sha(patch(orig,parent))==read(r.parent/'EXPERT_FIRST/proposal.json')['patch_sha256']
src=parent.copy()
k='lay.experts.shared_down }, prefetch_budget / 2);\n    } else'
budget='prefetch_budget * 3 / 4' if arm=='BUDGET12' else 'prefetch_budget'
replace(src,n,k,'lay.experts.shared_down }, '+budget+');\n    } else')
replace(src,n,'rsi solo EXPERT_FIRST','rsi solo '+arm)
d=r/arm;d.mkdir()
inc=patch(parent,src);full=patch(orig,src)
(d/'increment.patch').write_bytes(inc);(d/'candidate.patch').write_bytes(full)
write_json(d/'proposal.json',{**meta,'target':arm,'hypothesis':p['hypothesis'],'source_files':{k:sha(v.encode()) for k,v in orig.items()},'parent_sha256':sha(patch(orig,parent)),'child_sha256':sha(inc),'patch_sha256':sha(full)})
compile_patch(cfg,d,d/'build')
prot=read(r/'protocol.json');prot['independent']=prot['train'];write_json(r/'train-pair.json',prot)
subprocess.run([sys.executable,'-u',str(r/'service.py'),'confirm',arm,'train-pair.json'],check=True)
dev=read(d/'confirm/result.json');a,b=[dev['scores'][x]['tps'] for x in 'AB']
frozen=dev['match'] and b>a
write_json(r/'selection.json',dict(selected=arm if frozen else None,dev=dev['scores'],pairs=dev['pairs'],quality=dev['match']))
print('dev',a,b,'frozen',frozen,flush=True)
if frozen:
 subprocess.run([sys.executable,'-u',str(r/'service.py'),'historical',arm],check=True)
 test=read(d/'historical/result.json');a,b=[test['scores'][x]['tps'] for x in 'AB']
 write_json(r/'decision.json',dict(selected=arm,qualified=b>a and test['match'],scores=test['scores'],pairs=test['pairs'],quality=test['match']))
else:write_json(r/'decision.json',dict(selected=arm,qualified=False,reason='development gain gate'))
