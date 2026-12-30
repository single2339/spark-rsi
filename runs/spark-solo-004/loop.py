import json,subprocess,sys,time
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock,compile_patch
from spark_rsi.evolve import write_json
from source import sources,meta,base,patch,replace,sha,up
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
choices={'EXPERT_FIRST':'For TP2 narrow target verify windows (up to 4 rows), put the always-used shared expert gate and up weights first in the existing 8 MiB L2 prefetch budget, ahead of router weights. Arithmetic and byte budget unchanged.','FLOOR2':'For a sole neural draft chain of at most 3, verify at least two available candidates when both exist. Might amortize the expensive target expert round better, at risk of more verification rows.','ADAPT5':'After at least two draft tokens were just accepted (follow length >=3), allow 5-step neural drafts; otherwise keep cap3. The exact target verifier and confidence allocation stay unchanged.'}
def summary(path):
 d=read(path)
 return dict(scores=d['scores'],quality=d['match'],**{k:sum(x['speculative'][k] for x in d['rows']) for k in ('rounds','accepted','drafted')})
def propose(j,history):
 clocks={}
 for role,entries in read(r/'phases/profile.json').items():
    clock=next(x['round_clock_us'] for x in entries if 'round_clock_us' in x)
    clocks[role]={k:v[0] for k,v in clock.items() if isinstance(v,list) and not k.startswith('L')}
 options={k:v for k,v in choices.items() if k not in history}
 if j>1:options['FREEZE']='Freeze best measured qualifying arm, or retain baseline if all failed.'
 msg=f"""You are the RSI controller. Optimize single-stream Chinese generation on 2 GB10s TP2 with frozen solo-003 DeepSeek target and exact target verification. Goal 120 output tokens/s. Fresh measured GPU clock per verification round (microseconds per rank): {clocks}. Fresh real HTTP development results (paired output equality and natural EOS): {history}. Choose a next source patch from {options}. For trial 1 address the largest measured target phase directly. On trial 2 choose a new direction informed by trial 1. Stop after 3 or earlier if evidence is exhausted. New independent test is sealed until selection. Return JSON with keys candidate (exact label), rationale, prediction, failure_condition. No markdown."""
 body=dict(model=cfg['model'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=550,chat_template_kwargs={'thinking':False})
 write_json(r/f'round-{j}-input.json',body)
 with pair_lock():
    bench.preflight(cfg)
    with bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f: resp=json.load(f)
 write_json(r/f'round-{j}-response.json',resp)
 d=json.loads(resp['choices'][0]['message']['content'].strip().strip(chr(96)).removeprefix('json').strip())
 assert d['candidate'] in options,d
 write_json(r/f'round-{j}.json',d)
 print('Round',j,d,flush=True)
 return d
def make(arm,proposal):
 orig,parent=sources()
 name={'EXPERT_FIRST':'zig/src/families/dsv41/round.zig','FLOOR2':'zig/src/core/lanes/windows.zig','ADAPT5':'zig/src/core/lanes/engine.zig'}[arm]
 if name not in orig:orig[name]=parent[name]=(up/name).read_text()
 src=parent.copy()
 notice=('const Notice = struct { var seen = std.atomic.Value(bool).init(false); };\n        if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic)) std.debug.print("rsi solo '+arm+'\\n", .{});')
 if arm=='EXPERT_FIRST':
    k='    try rd.prefetch(e, &.{ .{ lay.hc_ffn[0], hcFnBytes(c) }, .{ lay.gate_w, @as(u64, c.experts) * c.hidden * 2 }, lay.experts.shared_gate, lay.experts.shared_up, lay.experts.shared_down }, prefetch_budget / 2);'
    replace(src,name,k,'    if (R <= 4 and rd.pf != null and e.world == 2 and c.hidden == 5120) {\n        '+notice+'\n        try rd.prefetch(e, &.{ lay.experts.shared_gate, lay.experts.shared_up, .{ lay.hc_ffn[0], hcFnBytes(c) }, .{ lay.gate_w, @as(u64, c.experts) * c.hidden * 2 }, lay.experts.shared_down }, prefetch_budget / 2);\n    } else '+k.strip())
 elif arm=='FLOOR2':
    k='    for (plans, probs, counts) |*p, chances, c| {'
    replace(src,name,k,'    if (e.alone and plans.len == 1 and e.cfg.solo_draft_cap == 3 and plans[0].kind == .head and plans[0].parents == null and plans[0].lanes == null and plans[0].held >= 2 and plans[0].held <= 3 and e.cfg.batch_rows >= 3 and counts[0] < 2) {\n        '+notice+'\n        counts[0] = 2;\n    }\n'+k)
 else:
    k='            if (e.alone and !requests[0].early'
    replace(src,name,k,'            const cap: u32 = if (e.cfg.solo_draft_cap == 3 and requests[0].follow.len >= 3) 5 else e.cfg.solo_draft_cap;\n'+k)
    replace(src,name,'requests[0].depth > e.cfg.solo_draft_cap','requests[0].depth > cap')
    replace(src,name,'one[0].depth = e.cfg.solo_draft_cap;','one[0].depth = cap;\n                if (cap == 5) {\n                    '+notice+'\n                }')
 d=r/arm;d.mkdir()
 inc=patch(parent,src);full=patch(orig,src)
 (d/'increment.patch').write_bytes(inc);(d/'candidate.patch').write_bytes(full)
 write_json(d/'proposal.json',{**meta,'target':arm,'hypothesis':proposal['rationale'],'source_files':{k:sha(v.encode()) for k,v in orig.items()},'parent_sha256':meta['patch_sha256'],'child_sha256':sha(inc),'patch_sha256':sha(full)})
 return d
history={'solo-003':summary(r/'solo-003/screen/result.json')}
for j in (1,2,3):
 p=propose(j,history);arm=p['candidate']
 if arm=='FREEZE':break
 d=make(arm,p)
 compile_patch(cfg,d,d/'build')
 subprocess.run([sys.executable,'-u',str(r/'service.py'),'screen',arm],check=True)
 history[arm]=summary(d/'screen/result.json')
winners=[a for a,x in history.items() if a!='solo-003' and x['quality'] and x['scores']['B']['tps']>history['solo-003']['scores']['A']['tps']]
winner=max(winners,key=lambda a:history[a]['scores']['B']['tps'],default=None)
write_json(r/'selection.json',dict(selected=winner,history=history))
print('Frozen',winner,flush=True)
if winner:
 subprocess.run([sys.executable,'-u',str(r/'service.py'),'confirm',winner],check=True)
 d=read(r/winner/'confirm/result.json')
 passed=d['match'] and d['scores']['B']['tps']>d['scores']['A']['tps'] and d['scores']['B']['e2e']>=d['scores']['A']['e2e']
 write_json(r/'decision.json',dict(qualified=passed,selected=winner,match=d['match'],scores=d['scores'],pairs=d['pairs']))
else:write_json(r/'decision.json',dict(qualified=False,selected=None))
