from pathlib import Path
import base64,json,struct
from collections import defaultdict
from itertools import islice
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p): return json.loads(Path(p).read_text())
def unpack(encoded,fmt):
    return list(struct.iter_unpack('<'+fmt,base64.b64decode(encoded,validate=True)))
raw=read(r/'measure/profile.json')
requests=read(r/'measure/protocol.json')['requests']
actual={t['name']:t['reply'] for t in raw['head'] if 'reply' in t}
gold={t['name']:t['reply'] for t in read('runs/spark-code-006/routes-16/profile.json')['head'] if 'reply' in t}
assert actual==gold
expected=[q['prompt']+gold[q['name']] for q in requests]
reference=read('runs/spark-code-006/routes-16/summary.json')['head']
def parse(log):
    sizes={}
    rounds=[]
    for x in log:
        if 'identity_sizes' in x:
            sizes[x['identity_sizes']]=[n for n, in unpack(x['data'],'Q')]
        if 'identity_rows' in x:
            rounds.append((unpack(x['identity_rows'],'qqq'),{}))
        if 'identity_picks' in x:
            rounds[-1][1][x['identity_picks']]=unpack(x['data'],'7i')
    assert len(rounds)==13 and len(sizes)==40 and all(len(x)==385 for x in sizes.values())
    assert all(len(layers)==40 and all(len(ids)==len(rows) for ids in layers.values()) for rows,layers in rounds)
    return sizes,rounds
sizes,rounds=parse(raw['head'])
assert (sizes,rounds)==parse(raw['worker'])
def cost(rows):
    return sum(sum(sizes[l][eid] for eid in {i for rr in rows for i in rr[l]}) for l in range(40))
path=defaultdict(dict)
total=0
rejected=0
all_row_count=0
valid_row_count=0
duplicate_count=0
valid_cost=0
for (rows,layers),ref in zip(rounds,reference['rounds']):
    ordered=[[layers[l][i] for l in range(40)] for i in range(len(rows))]
    full=cost(ordered)
    assert full==ref['gate_up']+ref['down']
    total+=full
    ok={}
    selected=[]
    for (slot,pos,token),rr in zip(rows,ordered):
        assert slot in range(len(requests)) and pos>=len(requests[slot]['prompt'])-1
        ok[slot]=ok.get(slot,True) and pos<len(expected[slot]) and token==expected[slot][pos]
        all_row_count+=1
        if not ok[slot]:
            rejected+=1
            continue
        valid_row_count+=1
        selected.append(rr)
        if pos in path[slot]:
            duplicate_count+=1
            assert path[slot][pos]==rr
        path[slot][pos]=rr
    valid_cost+=cost(selected)
streams=[]
for slot,sequence in enumerate(expected):
    positions=sorted(path[slot])
    assert positions==list(range(positions[0],positions[-1]+1)),(slot,positions)
    assert positions[0] in (len(requests[slot]['prompt'])-1,len(requests[slot]['prompt']))
    assert positions[-1] in (len(sequence)-1,len(sequence)-2),(slot,positions[-1],len(sequence))
    streams.append([path[slot][p] for p in positions])
sim=[]
for chunk in (1,2,4,6,8,12,16,24,32,64,128):
    batches=[[row for stream in streams for row in stream[i:i+chunk]] for i in range(0,max(map(len,streams)),chunk)]
    costs=[cost(batch) for batch in batches]
    sim.append(dict(correct_rows_per_stream=chunk,batches=len(batches),max_rows=max(map(len,batches)),logical_GB=sum(costs)/1e9))
summary=dict(actual_GB=total/1e9,actual_rows=all_row_count,invalid_rows=rejected,correct_rows=valid_row_count,
             duplicate_rows=duplicate_count,actual_groups_correct_rows_only_GB=valid_cost/1e9,
             distinct_correct_positions=list(map(len,streams)),perfect_future_groups=sim)
write_json(r/'measure/analysis.json',summary)
print(summary)
def drafts(log):
    return [(x['slot'],x['draft_anchor'],x['id'],tuple(k for k, in unpack(x['first'],'q')),tuple(k for k, in unpack(x['second'],'q'))) for x in log if 'draft_anchor' in x]
blocks=drafts(raw['head'])
assert blocks and blocks==drafts(raw['worker'])
results=[]
for slot in range(len(requests)):
    seq=expected[slot]
    outcomes=[]
    for owner,pos,token,one,two in blocks:
        if owner!=slot:continue
        assert seq[pos]==token
        def prefix(tokens,offset):
            matched=0
            for j,t in enumerate(tokens):
                if offset+j>=len(seq) or seq[offset+j]!=t:break
                matched+=1
            return matched
        first=prefix(one,pos+1)
        second=prefix(two,pos+1+len(one)) if first==len(one) else 0
        eligible=first==len(one) and pos+len(one)+1<len(seq)
        outcomes.append(dict(first=first,asked=len(one),eligible=eligible,extra=second))
    assert outcomes
    results.append(dict(task=requests[slot]['name'],proposals=len(outcomes),full_first_with_tokens_left=sum(x['eligible'] for x in outcomes),
                        first_matches=sum(x['first'] for x in outcomes),extended_matches=sum(x['extra'] for x in outcomes),
                        best_extra=max(x['extra'] for x in outcomes),outcomes=outcomes))
write_json(r/'measure/extension.json',results)
print([(x['task'],x['proposals'],x['full_first_with_tokens_left'],x['extended_matches']) for x in results])
