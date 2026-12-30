"""Time native eager incremental generation, then verify independently using the full target."""
import base64,json,os,sys,subprocess,struct
from pathlib import Path
from statistics import median
from concurrent.futures import ThreadPoolExecutor
from spark_rsi.engine_code import CodeController,ssh,pair_lock
from spark_rsi.bench import preflight
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('runs/spark-code-032/wide/train-protocol.json')['profile']
cases=[read('runs/spark-code-034/independent-input.json'),read(r.parent/'live/independent-input.json')]
def replay(out,binary,requests):
    if (out/'final-health.json').exists():return
    out.mkdir()
    try:
        with pair_lock(),CodeController(cfg,out) as ctrl:
            preflight(cfg)
            ctrl.phase,ctrl.current='changing',None;ctrl.journal()
            for h,role in ctrl.nodes:ctrl.remote(h,role,'stop')
            for h,role in ctrl.nodes:ctrl.remote(h,role,'prepare',phase_profile=True,requests=requests,profile=profile,inflight=4,binary=binary,native_timing=True)
            for h,role in reversed(ctrl.nodes):ctrl.remote(h,role,'start')
            def collect(node):
                h,role=node
                rc=ssh(h,'docker wait dsv41-1017-exl3-tf',timeout=300).strip()
                log=ssh(h,'docker logs dsv41-1017-exl3-tf 2>&1');(out/(role+'.log')).write_text(log)
                assert rc=='0',(role,log[-1100:])
            with ThreadPoolExecutor(2) as pool:list(pool.map(collect,ctrl.nodes))
    finally:
        if (out/'engine-transaction.json').exists():subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
def events(out,role):return [json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
def request(i,j,q,prompt,cap):return dict(name=f'g{i}-q{j}',prompt=prompt,max_tokens=cap)
req=[request(i,j,q,q['prompt'],q['max_tokens']) for i in range(16) for j,q in enumerate(cases[i//8])]
out=r/'generation'
replay(out,read(r/'trace-build.json')['sha256'],req)
def summarize_generation(out):
    h,w=map(lambda role:events(out,role),('head','worker'))
    arms=[0,1,0,1,1,0,0,1]*2
    for log in (h,w):
        assert [x['thin'] for x in log if 'thin_group' in x]==arms
        assert {v['thin_route_prompt'] for v in log if 'thin_route_prompt' in v}=={0,1}
    replies={v['name']:v for v in h if 'reply'in v}
    assert len(replies)==len(req)
    timed={x['group']-1:x['engine_ns']/1e6 for x in h if 'group'in x and 'engine_ns'in x}
    assert set(timed)==set(range(16))
    drafts=[];stats=[]
    for split,qs in enumerate(cases):
        outputs={}
        for i in range(split*8,split*8+8):
            generated=[]
            for j,q in enumerate(qs):
                x=replies[f'g{i}-q{j}'];assert x['reason']=='stop' and x['reply'][-1]==1
                if not arms[i]:assert x['reply']==q['oracle']
                generated.append(x['reply'])
            if arms[i] not in outputs:outputs[arms[i]]=generated
            else:assert outputs[arms[i]]==generated
        drafts.append(outputs[1])
        idx=range(split*8+2,split*8+8)
        stats.append(dict(full_ms=[timed[i] for i in idx if not arms[i]],thin_ms=[timed[i] for i in idx if arms[i]]))
    return drafts,stats
drafts,stats=summarize_generation(r/'generation')
profile={**profile,'drafts':1}
out=r/'generation-dspark'
replay(out,read(r/'trace-build.json')['sha256'],req)
spec,spec_stats=summarize_generation(out)
for split,s in enumerate(stats):
    s['dspark_thin_ms']=spec_stats[split]['thin_ms']
    s['dspark_full_ms']=spec_stats[split]['full_ms']
    s['dspark_matches_nospec']=spec[split]==drafts[split]
profile={**profile,'drafts':0}
write_json(r/'generated.json',dict(provisional=drafts,timings=stats,dspark_provisional=spec))
# Verify each generated path from its raw prompt; the full target sees the actual provisional IDs.
# Keep the existing 12-batch template's sixteen-row projection samples. Two cases alternate.
qs=[request(i,j,q,q['prompt']+drafts[i%2][j][:-1],1) for i in range(12) for j,q in enumerate(cases[i%2])]
out=r/'verification'
replay(out,read('runs/spark-code-034/joint/trace-build.json')['sha256'],qs)
def verify(rows):return {(x['joint_group'],x['stream']):[n[0] for n in struct.iter_unpack('<I',base64.b64decode(x['tokens'],validate=True))] for x in rows if 'joint_group'in x}
h,w=map(lambda role:events(out,role),('head','worker'))
pred=verify(h);assert pred==verify(w) and len(pred)==48
times=[{x['joint_timing']:x for x in ss if 'joint_timing'in x} for ss in (h,w)]
need=[]
for split,group in enumerate(cases):
    prefixes=[];bad=[]
    for j,q in enumerate(group):
        ref=drafts[split][j]
        for i in range(split,12,2):
            assert len(pred[i,j])==len(ref)
            hits=next((n for n,(a,b) in enumerate(zip(pred[i,j],ref,strict=True)) if a!=b),len(ref))
            assert pred[i,j][:min(hits+1,len(ref))]==q['oracle'][:min(hits+1,len(ref))]
            if i==split:first=hits
            assert hits==first
        prefixes.append(first)
        if first!=len(ref):bad.append(j)
    ids=[i for i in range(2,12) if i%2==split and times[0][i]['tile']==16]
    assert ids
    ms=[max(t[i]['full_ns'] for t in times)/1e6 for i in ids]
    stats[split].update(verified_prefix_including_eos=prefixes,provisional_lengths=[len(x) for x in drafts[split]],needs_fallback=bad,verify_ms=ms,
       separate_stage_medians_ms=median(stats[split]['thin_ms'])+median(ms))
    if bad:need.append(split)
# Any failed lane is resolved by actual full autoregressive generation in its own batch.
if need:
    out=r/'fallback'
    req=[request(i,j,q,q['prompt'],q['max_tokens']) for i,split in enumerate(need) for j,q in enumerate(cases[split])]
    # First group runs full; use original diagnostic executable for all fallback groups instead.
    replay(out,read('runs/spark-code-031/clock/trace-build.json')['sha256'],req)
    rr={x['name']:x for x in events(out,'head') if 'reply'in x}
    for i,split in enumerate(need):
        for j,q in enumerate(cases[split]):
            x=rr[f'g{i}-q{j}'];assert x['reason']=='stop' and x['reply']==q['oracle']
for split,group in enumerate(cases):
    for j,q in enumerate(group):
        if j not in stats[split]['needs_fallback']:assert drafts[split][j]==q['oracle']
write_json(r/'result.json',dict(cases=dict(zip(['transfer034','fresh042'],stats,strict=True)),exact=True,scope='True autoregressive KV-cached four-expert provisional generation. Separate full six-expert causal prompt+draft verification. Fresh native launches, no reference tokens supplied. Stage medians exclude any fallback, launch and transport costs; standalone native timings are not HTTP benchmark results.'))
