"""Measure the same joint target forward, varying only the partition of its actual routed rows."""
import base64,json,statistics,struct,sys
from pathlib import Path
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
arms=[0,1,0,1,1,0,1,0,0,1,0,0,0,1]
for split in ('train','independent'):
    orig=read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4] if split=='train' else read(r.parent/'independent-input.json')
    p=read(r.parent/'joint'/(split+'-protocol.json'));jobs=p['requests'][:]
    for g in (12,13):
        for j,q in enumerate(jobs[:4]):jobs.append({**q,'name':f'g{g}-q{j}'})
    digest=read(r/'trace-build.json')['sha256']
    write_json(r/(split+'-protocol.json'),dict(requests=jobs,arms=arms,binary=digest,profile=p['profile'],scope='Same full joint forward, same batched head. Split arm processes prompt expert rows, then future expert rows. Below 64 future rows pad to the native 64-row minimum; discard padded outputs. Groups 2-9 uninstrumented; 12 and 13 collect 5 exclusive CUDA intervals per expert call.'))
    out=r/split
    if not (out/'head.log').exists():replay(read('domains/spark/engine-config.json'),p['profile'],digest,jobs,out)
    summaries={};all_preds={}
    for role in ('head','worker'):
        records=[json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
        pred={(x['joint_group'],x['stream']):[a[0] for a in struct.iter_unpack('<I',base64.b64decode(x['tokens']))] for x in records if 'joint_group' in x}
        assert len(pred)==56
        times=[x for x in records if 'joint_timing' in x]
        assert [x['joint_timing'] for x in times]==list(range(14)) and all(x['tile']==16 for x in times)
        errs=[]
        for (g,j),v in pred.items():
            if g!=11 and v!=orig[j]['oracle']:errs.append((g,j))
        all_preds[role]=pred
        metrics={}
        for arm in (0,1):
            samples=[t for j,t in enumerate(times) if 2<=j<=9 and arms[j]==arm]
            phases=[x for x in records if x.get('expert_sample')==12+arm]
            assert [x['call'] for x in phases]==list(range(40 if arm==0 else 80))
            phase_ms={name:sum(x['ms'][i] for x in phases) for i,name in enumerate(('route_and_rotate','gate_up','activation','down','combine'))}
            metrics[arm]=dict(full_ms=statistics.mean(t['full_ns'] for t in samples)/1e6,trunk_ms=statistics.mean(t['trunk_ns'] for t in samples)/1e6,
                phases_ms=phase_ms,total_experts_ms=sum(phase_ms.values()),timed_samples_ms=[t['full_ns']/1e6 for t in samples])
        if role=='head':
            replies=[x for x in records if 'reply' in x];assert len(replies)==56
            eos=sum(x['reason']=='stop' and x['reply']==[1] for x in replies if not x['name'].startswith('g11-'))
        summaries[role]=dict(arms=metrics,clean_differences=errs)
    assert all_preds['head']==all_preds['worker']
    q=p['corrupt_stream'];bad=p['corrupt_offset'];test=jobs[11*4+q]['prompt'][len(orig[q]['prompt']):]
    y=all_preds['head'][11,q];first=next((j for j,(a,b) in enumerate(zip(y,test)) if a!=b),None)
    write_json(out/'result.json',dict(ranks=summaries,clean_eos=eos,clean_answers=52-len(summaries['head']['clean_differences']),
       negative_control_pass=first==bad and y[bad]==orig[q]['oracle'][bad],future_padding=max(0,64-sum(len(x['oracle'])-1 for x in orig))))
    print(split,[(role,[(round(v['full_ms'],1),round(v['total_experts_ms'],1)) for v in d['arms'].values()]) for role,d in summaries.items()],eos,flush=True)
