"""Measure an optimistic upper bound on lossless reuse of complete expert evaluations."""
import base64,collections,json,runpy,struct,sys
from pathlib import Path
from spark_rsi.evolve import write_json

sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
root=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
sizes=runpy.run_path('runs/spark-code-030/expert-budget.py')['sizes']
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
binary=read(root/'trace-build.json')['sha256']
result={}
for split,qs in [('train',read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]),('transfer034',read('runs/spark-code-034/independent-input.json')),('transfer039',read('runs/spark-code-040/independent-input.json'))]:
    jobs=[{k:q[k] for k in ('name','prompt','max_tokens')} for q in qs]
    out=root/split
    if not (out/'final-health.json').exists():replay(cfg,profile,binary,jobs,out)
    ranks={}
    for rank in ('head','worker'):
        records=[json.loads(l) for l in (out/(rank+'.log')).read_text().splitlines() if l.startswith('{')]
        assert [x['rsi_moe_batch'] for x in records if 'rsi_moe_batch' in x]==[4]
        if rank=='head':
            replies=[v for v in records if 'reply'in v]
            assert len(replies)==4 and all(v['reason']=='stop' for v in replies)
            assert {v['name']:v['reply'] for v in replies}=={q['name']:q['oracle'] for q in qs}
        waves=[]
        for v in records:
            if 'rsi_moe_layer' not in v:continue
            li=v['rsi_moe_layer'];kind=v['kind']
            keys=[h for h, in struct.iter_unpack('<Q',base64.b64decode(v['hash'],validate=True))]
            picks=list(struct.iter_unpack('<7i',base64.b64decode(v['pick'],validate=True)))
            assert len(keys)==len(picks)>0 and all(len(set(p))==7 and 384 in p and all(0<=e<=384 for e in p) for p in picks)
            if not waves or waves[-1][:2]!=(kind,li):waves.append((kind,li,[]))
            waves[-1][2].extend(zip(keys,picks))
        assert [l for k,l,a in waves if k==0]==list(range(40))
        verify=[l for k,l,a in waves if k==1];assert verify==list(range(40))*(len(verify)//40) and verify
        seen=[set() for _ in range(40)];counters=[collections.Counter(),collections.Counter()]
        for kind,li,rows in waves:
            counts=counters[kind];counts['layer_calls']+=1
            needs=set();all_ex=set();new=set()
            for h,ids in rows:
                counts['input_rows']+=1
                for e in ids:
                    pair=(h,e);all_ex.add(e);counts['expert_row_evaluations']+=1
                    if pair in seen[li]:counts['hit_prior_waves']+=1
                    elif pair in new:counts['hit_in_wave']+=1
                    else:needs.add(e);new.add(pair)
            seen[li].update(new)
            counts['routed_projection_bytes']+=sum(sizes[li][e] for e in all_ex)
            counts['avoidable_projection_bytes']+=sum(sizes[li][e] for e in all_ex-needs)
        ranks[rank]=[dict(c) for c in counters]
    assert ranks['head']==ranks['worker']
    result[split]=dict(zip(('prefill','verify'),ranks['head']))
    write_json(root/'result.json',dict(scope='Optimistic, unlimited storage per request batch, free lookup, permits both within-wave and cross-kernel reuse. Compare 64-bit fingerprints of all 5120 BF16 input elements and exact (layer,expert). Hash collisions can only overstate hits. Omit weight read only if every row for that expert was reusable. Logical packed projection bytes per rank.',cases=result))
