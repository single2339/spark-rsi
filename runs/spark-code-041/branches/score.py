"""Oracle upper bounds for a root fork and an unrestricted breadth-at-every-step draft."""
import base64,itertools,json,runpy,struct
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
lens=r.parent/'lens'
assert read(r/'evaluate/checked.json')['batches']==6
qs=read(lens/'workloads.json')[4:]
def parse(path,key,field):
    out={}
    for l in path.read_text().splitlines():
        if l.startswith('{"'+key+'"'):
            v=json.loads(l);k=(v['batch'],v['slot'],v[key]);assert k not in out
            out[k]=[x for x, in struct.iter_unpack('<I',base64.b64decode(v[field],validate=True))]
    return out
sync=r.parent/'readout-sync'
ranks=parse(sync/'evaluate/head.log','lens_rank_arm','order');assert len(ranks)==6*4*5
top=parse(sync/'evaluate/head.log','lens_arm','tokens')
for run in ('evaluate','repeat'):
    assert read(sync/run/'checked.json')['batches']==6
    for role in ('head','worker'):
        assert ranks==parse(sync/run/(role+'.log'),'lens_rank_arm','order')
        assert top==parse(sync/run/(role+'.log'),'lens_arm','tokens')
for (g,j,arm),vals in ranks.items():
    assert all(bool(k==1)==bool(p==y) for k,p,y in zip(vals,top[g,j,arm],qs[g][j]['gold'],strict=True))
    if arm==0:assert all(v==1 for v in vals)
old=Path('runs/spark-code-040');front=read(old/'prefix/frontier.json')['cases']
records=[json.loads(l) for l in (old/'prefix/capture/head.log').read_text().splitlines() if l.startswith('{')]
picks={(v['prefix_group']//2,v['layer'],v['request']):list(struct.iter_unpack('<7i',base64.b64decode(v['picks']))) for v in records if 'prefix_group'in v}
sizes=runpy.run_path('runs/spark-code-030/expert-budget.py')['sizes'];price={}
for li,v in sizes.items():
    for e,n in enumerate(v):price[n]=price.get(n,0)|(1<<(li*385+e))
def weight(bits):return sum(k*(mask&bits).bit_count() for k,mask in price.items())
out={}
for i,name in enumerate(('train','independent034','independent039')):
    lengths=front[name]['lengths'];feasible=[]
    if i:
        ref='runs/spark-code-034/joint/independent/result.json' if i==1 else old/'joint/independent/result.json'
        mask=read(ref)['ranks']['head']['masks']
        prompt=sum(mask[str(l)][0]<<(385*l) for l in range(40))
        left=[];right=[]
        for j,n in enumerate(lengths):
            tiles=[sum(sum(1<<(385*l+e) for e in picks[i,l,j][t]) for l in range(40)) for t in range(n)]
            a=[0];b=[0]
            for v in tiles:a.append(a[-1]|v)
            for v in reversed(tiles):b.append(b[-1]|v)
            left.append(a);right.append(b[::-1])
        for ks in itertools.product(*(range(n+1) for n in lengths)):
            first=prompt;tail=0
            for j,k in enumerate(ks):first|=left[j][k];tail|=right[j][k]
            charged=weight(first)+weight(tail)+(1+bool(tail))*(1946746880-(128<<20))
            if charged/273e6<=front[name]['budget_ms']:feasible.append(ks)
        assert len(feasible)==front[name]['feasible']
    stats={}
    for arm in (3,6,9,12):
        depth=(2,4,8,32)[arm//3-1]
        seq=[ranks[i,j,arm][:-1] for j in range(4)]
        lead=[ranks[i+3,j,arm][0] for j in range(4)]
        # The first prediction sees only the prompt; subsequent ranks use its correct continuation.
        seq=[[lead[j],*rows[1:]] if rows else [] for j,rows in enumerate(seq)]
        by_width={}
        for width in (1,2,4,8,16,32,64,128):
            upper=[];root_only=[]
            for j,lane in enumerate(seq):
                cap=next((t for t,k in enumerate(lane) if k>width),len(lane)) if lead[j]<=width else 0
                c1=next((t for t,k in enumerate(lane) if k>(1 if t else width)),len(lane)) if lead[j]<=width else 0
                upper.append(cap);root_only.append(c1)
            by_width[str(width)]=dict(free_tree=upper,root_only=root_only)
        minimum=None
        for ks in feasible:
            k=max((max(lead[j],*seq[j][:v]) for j,v in enumerate(ks) if v),default=1)
            if minimum is None or k<minimum['width']:minimum=dict(width=k,prefix=ks)
        stats[str(depth)]=dict(prompt_only_true_ranks=lead,future_rows=lengths,widths=by_width,minimum_width_for_oracle_byte_budget=minimum)
    out[name]=stats
write_json(r/'result.json',dict(scope='Measure true token rank on a fully known correct path only AFTER projecting both real shards, including actual prompt-only first logits. Free tree keeps ALL top-K continuations at every step with a free oracle choosing the right path. Root-only branches only on the first token and follows top-1 thereafter. This is a necessary coverage condition, not a proposed tree kernel, measured speedup or sufficient verifier budget.',reproducibility=dict(runs=2,ranks=2,identical_top1=sum(map(len,top.values())),identical_reference_ranks=sum(map(len,ranks.values()))),cases=out))
