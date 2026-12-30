"""Bound two-stage pipeline time on fixed observed routes, including overlap, repeat reads and stage capacity."""
import base64,itertools,json,struct
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def mask(s):return int.from_bytes(base64.b64decode(s,validate=True),'little')
cases=('train','independent034','independent039')
budgets=read('runs/spark-code-040/prefix/frontier.json')['cases']
all_records=read(r/'masks.json')
sizes={v['identity_sizes']:[x[0] for x in struct.iter_unpack('<Q',base64.b64decode(v['data']))] for v in read('runs/spark-code-008/route-identity/measure/profile.json')['head'] if 'identity_sizes' in v}
assert len(sizes)==40
traffic=read('runs/spark-code-026/traffic.json')['ranks']
dense=[max(sum(rank['layers'][li].values()) for rank in traffic) for li in range(40)]
heads=[sum(v[3] for k,v in rank['parts'].items() if k.startswith('head|') and k.endswith('|tr')) for rank in read('runs/spark-code-040/rank-segments.json')]
assert min(heads)>0
peak=273e6 # bytes per millisecond
allowance=128*1024**2
capacity=121*1024**3
stage_weight=[0]
for li in range(40):stage_weight.append(stage_weight[-1]+2*sum(sizes[li])+dense[li])
plans=set()
for perm in itertools.permutations(range(4)):
    for boundaries in range(8):
        groups=[0]
        for j,stream in enumerate(perm):
            if j and boundaries&(1<<(j-1)):groups.append(0)
            groups[-1]|=1<<stream
        plans.add(tuple(groups))
assert len(plans)==75
def layer_bytes(rows,li):
    return sum(2*size for expert,size in enumerate(sizes[li]) if rows>>expert&1)
def evaluate(name,field,frozen=None):
    case=cases.index(name)
    masks={(v['layer'],v['request']):mask(v[field]) for v in all_records if v['pipeline_group']==2*case}
    assert len(masks)==160
    costs={}
    for group in range(1,16):
        cumulative=[0]
        for li in range(40):
            selected=0
            for j in range(4):
                if group>>j&1:selected|=masks[li,j]
            cumulative.append(cumulative[-1]+layer_bytes(selected,li)+dense[li])
        costs[group]=cumulative
    # Cross-check the single group's full expert bytes against the independent prior device scan.
    if field=='all':
        measured=read('runs/spark-code-040/scan/result.json')['ranks']
        target=sum(rank[name]['joint']['expert_bytes'] for rank in measured.values())
        assert costs[15][-1]-sum(dense)==target
    best=None;chosen=None;eligible=0;by_count={};splits=[]
    for split in range(1,40):
        footprint=[stage_weight[split],stage_weight[-1]-stage_weight[split]+sum(heads)]
        if max(footprint)>capacity:continue
        splits.append(split)
        for groups in sorted(plans):
            first=last=0
            for group in groups:
                weights=costs[group]
                first+=max(0,weights[split]-allowance)/peak
                last=max(first,last)+max(0,weights[-1]-weights[split]+sum(heads)-allowance)/peak
            item=dict(split=split,groups=list(groups),optimistic_ms=last,partial_resident_GB=[x/1e9 for x in footprint])
            if len(groups) not in by_count or last<by_count[len(groups)]['optimistic_ms']:by_count[len(groups)]=item
            if best is None or last<best['optimistic_ms']:best=item
            if frozen and split==frozen['split'] and list(groups)==frozen['groups']:chosen=item
            eligible+=1
    assert best and (frozen is None or chosen)
    return dict(best=best,train_plan=chosen or best,feasible_configurations=eligible,best_by_number_of_groups=by_count,eligible_splits=splits,budget_ms=budgets[name]['budget_ms'])
result={field:{} for field in ['all','prompt']}
for field in result:
    chosen=None
    for name in cases:
        result[field][name]=evaluate(name,field,chosen)
        if name=='train':chosen=result[field][name]['best']
write_json(r/'result.json',dict(cases=result,ordered_partitions=len(plans),stage_splits_examined=39,peak_GBs_per_device=273,
 free_bytes_per_stage_microbatch=allowance,capacity_GiB=121,
 assumptions='Per-request routes actually observed on both TP ranks. Two contiguous pipeline stages with both original expert shards locally. Model equation tracks pipeline fill and drain for four requests. Each stage gets an optimistic 128 MiB free per group; count distinct EXPERT trellises and at least the larger TP shard for five dense families, both head trellises on stage 2. Each stage streams at peak with free math, transfer, KV, non-counted weights, logits scoring, draft, and HTTP. Resident-size filter counts only these weights, omitting real overhead. Groups are four-bit request masks. Looks at this two-stage design only.'))
