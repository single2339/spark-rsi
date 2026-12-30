"""Compare private, one-slot counterfactuals to the actual rank-local target MoE output."""
import base64,collections,json,runpy,struct,sys
from pathlib import Path
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
sizes=runpy.run_path('runs/spark-code-030/expert-budget.py')['sizes']
cfg=read('domains/spark/engine-config.json');profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
binary=read(r/'trace-build.json')['sha256'];d={}
for name,qs in [('train',read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]),('transfer039',read('runs/spark-code-040/independent-input.json'))]:
    out=r/name;jobs=[{k:v[k] for k in ('name','prompt','max_tokens')} for v in qs]
    if not (out/'final-health.json').exists():replay(cfg,profile,binary,jobs,out)
    events={}
    for rank in ('head','worker'):
        data=[json.loads(l) for l in (out/(rank+'.log')).read_text().splitlines() if l.startswith('{')]
        if rank=='head':
            replies=[x for x in data if 'reply'in x]
            assert len(replies)==4 and all(v['reason']=='stop' for v in replies)
            assert {v['name']:v['reply'] for v in replies}=={q['name']:q['oracle'] for q in qs}
        events[rank]=[v for v in data if 'slot_layer'in v]
    count=collections.Counter()
    for a,b in zip(*events.values(),strict=True):
        for k in ('slot_layer','rows','zeros','ids'):assert a[k]==b[k]
        li,n=a['slot_layer'],a['rows'];assert li==count['layer_calls']%40
        ids=[v for v, in struct.iter_unpack('<i',base64.b64decode(a['ids']))]
        ca,cb=(base64.b64decode(q['equal']) for q in (a,b))
        assert len(ids)==len(ca)==len(cb)==7*n
        assert all(0<=i<385 and x in (0,1) and y in (0,1) for i,x,y in zip(ids,ca,cb,strict=True))
        same={i:True for i in ids}
        for i,x,y in zip(ids,ca,cb,strict=True):
            same[i] &= bool(x and y)
            count['unchanged_on_head']+=x;count['unchanged_on_worker']+=y;count['unchanged_on_both']+=x and y
        count['actual_zero_weights']+=a['zeros']
        count['row_slot_cases']+=len(ids);count['full_control_words_per_rank']+=n*5120
        count['counterfactual_words_per_rank']+=n*5120*7;count['layer_calls']+=1
        count['expert_visits']+=len(same);count['visits_individually_omittable']+=sum(same.values())
        count['logical_bytes_per_rank']+=sum(sizes[li][i] for i in same)
        count['individually_omittable_bytes_per_rank']+=sum(sizes[li][i] for i,ok in same.items() if ok)
    assert count['layer_calls']>0 and count['layer_calls']%40==0
    d[name]=dict(count)
    write_json(r/'result.json',dict(scope='For each verify layer and row run unchanged target computation plus seven private same-route replays, zeroing a different slot coefficient. Compare all 5120 FP32 words on each rank; require exact unchanged control. Counts describe individually omittable contributions under a rank-local bitwise constraint, before further computation. No claim that a cheaper predictor can detect omissions, or that altered local outputs must change generated tokens.',cases=d))
