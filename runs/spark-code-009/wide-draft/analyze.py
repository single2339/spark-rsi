from pathlib import Path
import struct,base64,json
from collections import Counter
from spark_rsi.evolve import write_json
r=Path(__file__).parent; out=r/'measure'
def read(p): return json.loads(Path(p).read_text())
raw=read(out/'profile.json')
old=read('runs/spark-code-008/route-identity/measure/profile.json')
req=read(out/'protocol.json')['requests']
gold={x['name']:x['reply'] for x in old['head'] if 'reply'in x}
assert gold=={x['name']:x['reply'] for x in raw['head'] if 'reply' in x}
seq=[q['prompt']+gold[q['name']] for q in req]
def blocks(rows):return [x for x in rows if 'wide_draft' in x]
def ids(encoded):return [i for i, in struct.iter_unpack('<q',base64.b64decode(encoded,validate=True))]
head=blocks(raw['head']);worker=blocks(raw['worker']);assert len(head)==len(worker)==72
def matches(pos,guesses,stream):
    n=0
    for i,id in enumerate(guesses,pos+1):
        if i>=len(stream) or id!=stream[i]:break
        n+=1
    return n
result={}
for width in (6,8):
    samples=[];times=[];equal_depth=[];beyond_five=[]
    for a,b in zip(head,worker,strict=True):
        assert {k:v for k,v in a.items() if k!='ms'}=={k:v for k,v in b.items() if k!='ms'}
        if a['wide_draft']!=width:continue
        slot=a['slot'];pos=a['anchor'];original=ids(a['original']);predicted=ids(a['predicted'])
        assert seq[slot][pos]==a['id'] and len(predicted)==width and len(original)<=5
        samples.append((slot,matches(pos,original,seq[slot]),matches(pos,predicted,seq[slot])))
        equal_depth.append(matches(pos,predicted[:len(original)],seq[slot]))
        beyond_five.append(max(0,samples[-1][2]-5))
        if a['index']==0: times.append(a['ms'])
    result[str(width)]={'count':len(samples),'actual_width_native_matches':sum(q[1] for q in samples),
        'wide_matches':sum(q[2] for q in samples),'wide_prefix_histogram':dict(Counter(q[2] for q in samples)),
        'wide_matches_at_native_depth':sum(equal_depth),'extra_beyond_five':sum(beyond_five),'calls_over_five':sum(x>0 for x in beyond_five),'batches':len(times),'draft_ms':sum(times),
        'by_request':{task['name']:{'native':sum(n for j,n,w in samples if j==i),'wide':sum(w for j,n,w in samples if j==i)}
                    for i,task in enumerate(req)}}
write_json(out/'summary.json',result)
print(result)
