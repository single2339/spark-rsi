import base64,json,statistics,struct,sys
from pathlib import Path
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
order=[1,16,1,16,16,1,16,1,1,16,16,16]
def run(split,orig):
    cfg=read('domains/spark/engine-config.json')
    profile=read('runs/spark-code-032/wide/train-protocol.json')['profile']
    binary=read('runs/spark-code-034/joint/trace-build.json')['sha256'];rows=[]
    corrupt=next(j for j,q in enumerate(orig) if len(q['oracle'])>=5)
    at=2
    for g in range(len(order)):
        for j,q in enumerate(orig):
            assert q['oracle'][-1]==1 and 1 not in q['oracle'][:-1] and q['prompt'][-1]==128822 and q['prompt'].count(128822)==1
            proposed=q['oracle'][:-1].copy()
            if g==11 and j==corrupt:proposed[at]=17 if proposed[at]!=17 else 18
            rows.append(dict(name=f'g{g}-q{j}',prompt=q['prompt']+proposed,max_tokens=1))
    write_json(r/(split+'-protocol.json'),dict(requests=rows,profile=profile,binary=binary,order=order,corrupt_stream=corrupt,corrupt_offset=at,
        scope='Known non-EOS candidates are supplied once. The target must greedily predict every token and EOS. Groups 0,1 warm; 2..9 four paired batches; 10 route masks; 11 one intentionally wrong ID. Count as a target feasibility diagnostic only.'))
    out=r/split
    if not (out/'head.log').exists():replay(cfg,profile,binary,rows,out)
    data={k:[json.loads(l) for l in (out/(k+'.log')).read_text().splitlines() if l.startswith('{')] for k in ('head','worker')}
    result={};preds={}
    for rank,log in data.items():
        seen=[x for x in log if 'joint_group' in x];timing=[x for x in log if 'joint_timing' in x]
        assert len(seen)==48 and [x['joint_timing'] for x in timing]==list(range(12)) and [x['tile'] for x in timing]==order
        assert all(x['rows']==sum(len(q['prompt'])+len(q['oracle'])-1 for q in orig) for x in timing)
        preds[rank]={}
        for x in seen:
            g,j=x['joint_group'],x['stream'];v=[z[0] for z in struct.iter_unpack('<I',base64.b64decode(x['tokens'],validate=True))]
            assert (g,j) not in preds[rank];preds[rank][g,j]=v
        arms={}
        for a in (1,16):
            ts=[x for g,x in enumerate(timing) if 2<=g<=9 and order[g]==a]
            arms[a]=dict(backbone_ms=statistics.mean(x['trunk_ns'] for x in ts)/1e6,full_target_ms=statistics.mean(x['full_ns'] for x in ts)/1e6,
                heads_and_readout_ms=statistics.mean(x['full_ns']-x['trunk_ns'] for x in ts)/1e6)
        masks={x['joint_layer']:[int.from_bytes(base64.b64decode(x[k]),'little') for k in ('prompt','future')] for x in log if 'joint_layer'in x}
        assert set(masks)==set(range(40))
        result[rank]=dict(means=arms,timing=timing,masks=masks)
    assert preds['head']==preds['worker'] and result['head']['masks']==result['worker']['masks']
    parity={}
    for g in range(12):
        for j,q in enumerate(orig):
            want=q['oracle'];y=preds['head'][g,j]
            assert len(want)==len(y)
            diff=next((i for i,(x,z) in enumerate(zip(want,y)) if x!=z),None)
            parity[g,j]=diff
    clean={str(a):[dict(group=g,stream=j,first_difference=d) for (g,j),d in parity.items() if g<11 and order[g]==a and d is not None] for a in (1,16)}
    x=preds['head'][11,corrupt];prop=rows[-4+corrupt]['prompt'][len(orig[corrupt]['prompt']):]
    mismatch=next((i for i,(got,want) in enumerate(zip(x,prop)) if got!=want),None)
    import runpy
    sizes=runpy.run_path('runs/spark-code-030/expert-budget.py')['sizes']
    totals={k:0 for k in ('prompt','future','common','union')}
    for li,(a,b) in result['head']['masks'].items():
        for k,bits in zip(totals,(a,b,a&b,a|b)):totals[k]+=sum(v for expert,v in enumerate(sizes[li]) if bits>>expert&1)
    replies=[x for x in data['head'] if 'reply' in x];assert len(replies)==48
    stops=sum(x['reason']=='stop' and x['reply']==[1] for x in replies[:44])
    write_json(out/'result.json',dict(ranks=result,clean_mismatches=clean,complete_clean_answers=44-sum(len(v) for v in clean.values()),cli_clean_eos=stops,corrupt_offset=at,
         first_rejected=mismatch,negative_control_pass=(mismatch==at and x[at]==orig[corrupt]['oracle'][at]),expert_bytes_per_rank=totals,
         complete_tokens_per_batch=sum(len(q['oracle']) for q in orig)))
    print(split,result['head']['means'],{k:len(v) for k,v in clean.items()},mismatch,stops,totals,flush=True)
for split in sys.argv[1:]:
    orig=read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4] if split=='train' else read(r.parent/'independent-input.json')
    run(split,orig)
