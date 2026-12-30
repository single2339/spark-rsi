"""Exact offline minimum routed weight bytes in two groups for fixed recorded target routes."""
import base64,itertools,json,random,struct
from array import array
from pathlib import Path
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
p=Path('runs/spark-code-008/route-identity/measure');ref=read(p/'profile.json')
req=read(p/'protocol.json')['requests'];assert len(req)==4
reply={row['name']:row['reply'] for row in ref['head'] if 'reply' in row}
pre=read('runs/spark-code-009/replay/profile.json')
assert reply=={row['name']:row['reply'] for row in pre['head'] if 'reply' in row}
def parse(rank):
 sizes={};path=[{} for q in req]
 for record in ref[rank]:
    if 'identity_sizes' in record:
        sizes[record['identity_sizes']]=struct.unpack('<385Q',base64.b64decode(record['data']))
    if 'identity_rows' in record:
        rows=[];ok={}
        for s,pos,token in struct.iter_unpack('<qqq',base64.b64decode(record['identity_rows'])):
            offset=pos-len(req[s]['prompt']);seq=req[s]['prompt']+reply[req[s]['name']]
            ok[s]=ok.get(s,True) and 0<=pos<len(seq) and seq[pos]==token
            rows.append((s,offset,ok[s] and 0<=offset<len(reply[req[s]['name']])-1))
    if 'identity_picks' in record:
        li=record['identity_picks']
        for (s,x,valid),ids in zip(rows,struct.iter_unpack('<7i',base64.b64decode(record['data'])),strict=True):
            if valid:
                layer=path[s].setdefault(x,{})
                assert layer.get(li,ids)==ids
                layer[li]=ids
 first=set()
 for row in pre[rank]:
    if 'prefill_access' in row:
        li=row['prefill_access'];bits=int.from_bytes(base64.b64decode(row['mask']),'little')
        first.update((li,i) for i in range(385) if bits>>i&1)
 return sizes,path,first
sizes,paths,preitems=parse('head');assert (sizes,paths,preitems)==parse('worker')
steps=[]
for q,rows in zip(req,paths):
 n=len(reply[q['name']])-1;assert set(rows)==set(range(n))
 steps.append([{(l,i) for l,ids in rows[j].items() for i in ids} for j in range(n)])
 assert all(len(v)==40 for v in rows.values())
def weight(item):return sizes[item[0]][item[1]]
def cost(cut):
 left=preitems.copy();right=set()
 for n,stream in zip(cut,steps):
    for j,items in enumerate(stream):(left if j<n else right).update(items)
 return sum(map(weight,left)),sum(map(weight,right))
# For each expert the second group omits it when all cuts reach its last use.
# An expert absent in prefill also disappears from the first group when every cut precedes its first use.
dims=[len(s)+1 for s in steps];strides=[1]*4
for k in reversed(range(3)):strides[k]=dims[k+1]*strides[k+1]
size=dims[0]*strides[0];arr=array('q',[0])*size
def rectangle(lo,hi,delta):
 if any(x>=y for x,y in zip(lo,hi)):return
 opts=[[(x*stride,1)]+([(y*stride,-1)] if y<dim else []) for x,y,stride,dim in zip(lo,hi,strides,dims)]
 for a,b,c,d in itertools.product(*opts):arr[a[0]+b[0]+c[0]+d[0]]+=delta*a[1]*b[1]*c[1]*d[1]
bounds={}
for s,stream in enumerate(steps):
 for j,items in enumerate(stream,1):
    for item in items:
        first,last=bounds.setdefault(item,(dims.copy(),[0]*4));first[s]=min(first[s],j);last[s]=j
universe=preitems|set(bounds);total=sum(map(weight,universe))
arr[0]=2*total
for item in universe:
 first,last=bounds.get(item,(dims,[0]*4));w=weight(item)
 rectangle(last,dims,-w)
 if item not in preitems:rectangle([0]*4,first,-w)
for dim,stride in zip(dims,strides):
 block=dim*stride
 for base in range(0,size,block):
    for j in range(base+stride,base+block):arr[j]+=arr[j-stride]
def idx(c):return sum(n*s for n,s in zip(c,strides))
rng=random.Random(42)
for _ in range(48):
 c=[rng.randrange(dim) for dim in dims];assert arr[idx(c)]==sum(cost(c))
prompt_rows=sum(len(q['prompt']) for q in req)
best=None; examined=0
for i,c in enumerate(itertools.product(*(range(d) for d in dims))):
 if sum(c)+prompt_rows<=512:
    examined+=1
    if best is None or arr[i]<best[0]:best=arr[i],c
def report(c):
 a,b=cost(c);assert arr[idx(c)]==a+b
 return dict(prefix_lengths=list(c),first_rows=sum(c)+prompt_rows,remaining_rows=sum(map(len,steps))-sum(c),first_bytes=a,second_bytes=b,total_bytes=a+b)
res=dict(mode='correct future tokens known, one logical read per layer/expert/group',requests=[q['name'] for q in req],tested_partitions=examined,
 baseline_two_groups=report([0]*4),best_fit_512=report(best[1]),unlimited_group=report([d-1 for d in dims]),checked_ranks=2)
(r/'prefix-budget.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
