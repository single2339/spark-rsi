"""Falsify the first draft token and quantify a branch-free bound for the incumbent's real CUDA grids."""
import json
from pathlib import Path
from spark_rsi.evolve import write_json

root=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
reqs=read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]
predictions=[]
for q in reqs:
    last=q['prompt'][-1]; want=q['oracle'][0]
    last_content=next(t for t in reversed(q['prompt']) if t<128000)
    predictions.append(dict(request=q['name'],proposed=last,target=want,first_token_correct=last==want,
                            stripped_proposed=last_content,stripped_correct=last_content==want))
assert not any(v['first_token_correct'] for v in predictions)
out=Path('runs/spark-code-039/member-tiles/warm/reference')
def groups(rank):
    blocks=[]
    for line in (out/(rank+'.log')).read_text().splitlines():
        if not line.startswith('{'):continue
        v=json.loads(line)
        if 'group_prefill'in v:blocks.append([])
        if 'rsi_member_layer'in v:blocks[-1].append(v)
    return blocks
head=groups('head');worker=groups('worker')
head=head[:3];worker=[v for group in worker for v in group][:sum(map(len,head))] if worker else []
# The worker only logs the per-layer records in some capture formats.
rows=[v for group in head for v in group]
other=[json.loads(l) for l in (out/'worker.log').read_text().splitlines() if l.startswith('{"rsi_member_layer"')]
assert rows==other[:len(rows)]
def count(batch):
    p=minrisk=active=0
    for layer in batch:
        n=layer['rows'];mt=(n+15)//16
        old=7*n;new=6*n+1;assert layer['places']<=new<=old
        # Count X places with the observed gate/up and down grid multiplicities from the actual CUPTI database below.
        weight=cta_factor[n]
        p+=old*weight;minrisk+=new*weight;active+=layer['places']*weight
    return dict(layers=len(batch),launched=p,static_new=minrisk,actual_place_upper=active,
                removable_empty_ctas=p-minrisk,removed_fraction=1-minrisk/p)
import sqlite3
with sqlite3.connect('runs/spark-code-039/phases/trace/head.sqlite') as db:
    sql="SELECT s.value,k.gridX,k.gridY,k.gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName WHERE s.value IN ('rsi_batch_begin','rsi_verify_begin','rsi_verify_end','grouped_cp_kernel') ORDER BY k.start"
    grids=[];verify=False
    for name,x,y,z in db.execute(sql):
        if name=='rsi_batch_begin':grids.append([])
        elif name=='rsi_verify_begin':verify=True
        elif name=='rsi_verify_end':verify=False
        elif verify:grids[-1].append((x,y,z))
assert len(grids)==6
cta_factor={}
for b,grid in zip(head,grids[:3],strict=True):
    assert len(grid)==2*len(b)
    for j,layer in enumerate(b):
        n=layer['rows'];a,d=grid[2*j:2*j+2]
        assert a[0]==d[0]==n*7
        total=a[1]*a[2]+d[1]*d[2]
        assert cta_factor.setdefault(n,total)==total
review=dict(proposal='Reject before state mutation. The proposed first token is the literal last input ID, the assistant delimiter, on every training request. All four real targets disagree at that first position. No KV or sampler state needs to change to falsify the necessary condition.',training_first_tokens=predictions,
            rollback_audit='Model.snapCopy covers slot rings/raw KV and raw score. Compressed codes/scales are extent-owned. Lanes.snapSaveFnImpl requires an older aligned chunk boundary. A host cursor rewind is insufficient for arbitrary prompt suffixes; DSpark seed/taps must also match.',
            possible_distinct_followup='For the target verifier only, six routed IDs and one common expert imply at most 6*R+1 active places for R rows. The existing grid uses 7*R. Elide provably inactive CUDA blocks without changing weights, work for any active expert, numerical arithmetic, or transport. Time paired native and service runs before considering adoption.',
            observed_train_grids=[count(v) for v in head])
write_json(root/'next-review.json',review)
