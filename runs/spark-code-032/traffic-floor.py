"""Lower bounds for exact, separate target prefill and verification with captured routes."""
import json,math,runpy
from collections import defaultdict
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent;read=lambda p:json.loads(Path(p).read_text())
old=runpy.run_path(str(r.with_name('spark-code-030')/'expert-budget.py'));sizes=old['sizes']
reqs=read(old['root']/'protocol.json')['requests']
answers={x['name']:x['reply'] for x in old['data']['head'] if 'reply'in x}
seq=[q['prompt']+answers[q['name']] for q in reqs]
paths=[{} for _ in seq]
for wave,layers in old['rounds']:
    ok={}
    for j,(s,i,t) in enumerate(wave):
        ok[s]=ok.get(s,True) and i<len(seq[s]) and seq[s][i]==t
        if ok[s]:
            if i == len(seq[s])-1: continue  # EOS may be proposed, but is never needed as a target input.
            keys=frozenset((l,e) for l in range(40) for e in layers[l][j])
            assert paths[s].setdefault(i,keys)==keys
positions=defaultdict(lambda:defaultdict(list))
lengths=[]
for s,path in enumerate(paths):
    ix=sorted(path);assert ix==list(range(ix[0],ix[-1]+1))
    lengths.append(len(ix)-1)
    for i in ix[1:]:
        for key in path[i]:positions[key][s].append(i)
evidence=read(r.with_name('spark-code-026')/'traffic.json')['ranks']
# Source checks per call: the five packed attention projection families run on each non-empty
# target wave and the grouped prompt. Rank-cache metadata and device pointer-scan sizes agree.
dense={k:sum(n for l in evidence[0]['layers'] for name,n in l.items() if name.split('.')[0]==k) for k in ('wq_a','wq_b','wkv','wo_a','wo_b')}
assert all(sum(dense.values())==sum(sum(l.values()) for l in rank['layers'])==rank['total'] for rank in evidence)
old_floor=read(r.with_name('spark-code-031')/'horizon.json')
prefill=round(old_floor['prefill_GB']*1e9);cache=old_floor['cache_credit_bytes_per_wave'];goal=old_floor['goal_ms']
assert sum(dense.values())>cache
assert all(sorted(path)==list(range(len(q['prompt']),len(seq[j])-1)) for j,(q,path) in enumerate(zip(reqs,paths)))
def visits(ps,w):
    n=0;stop=-1
    for i in ps:
        if i>=stop:n+=1;stop=i+w
    return n
def floor(span,cap):
    width=min(span,cap);cap=min(cap,4*width)
    calls=max(math.ceil(max(lengths)/width),math.ceil(sum(lengths)/cap))
    expert=sum(sizes[l][e]*max(max(visits(p,width) for p in by_stream.values()),math.ceil(sum(map(len,by_stream.values()))/cap)) for (l,e),by_stream in positions.items())
    # T >= expert + k*(dense-cache); its slope is positive for both observed ranks.
    gb=expert+prefill+(1+calls)*(sum(dense.values())-cache)
    return dict(span=span,rows=cap,calls=calls,expert_decode_GB=expert/1e9,total_GB=gb/1e9,min_ms=gb/273e6,spare_ms=goal-gb/273e6)
cases=[floor(w,c) for w,c in [(9,20),(20,20),(32,32),(48,48),(64,64),(70,151),(9,36)]]
assert cases[1]['min_ms']>goal and cases[0]['min_ms']>=cases[1]['min_ms']
# Test every possible per-call row limit when an individual stream can occupy the entire call.
frontier=next((c for c in range(1,sum(lengths)+1) if floor(c,c)['min_ms']<=goal),None)
write_json(r/'traffic-floor.json',dict(dense_bytes=dense,dense_bytes_total=sum(dense.values()),cache_credit=cache,exclude_eos_inputs=True,free_first_row_per_stream=True,
    prefill_expert_bytes=prefill,tail_positions=lengths,goal_ms=goal,peak_GBs=273,first_uncertified_row_limit=frontier,cases=cases,
    scope='At each nonempty target verification call the current 40-layer path reads all five native attention weight families. Their rank-cache extents are disjoint from expert trellises. Give prefill and each call 128 MiB free on-chip weight retention, perfect free drafts, at most four streams, no false rows. Charge distinct current expert and projection bytes only, give all arithmetic/communication/host/other weights zero time. Sampled four training prompts, same true routes and separate prefill/decode, not a universal physical impossibility or measured elapsed time.'))
print(dense,frontier,[(x['span'],x['rows'],x['calls'],round(x['min_ms'],1)) for x in cases])
