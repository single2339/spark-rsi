import json, sqlite3
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
out=r/'reference'
def records(p):return [json.loads(s) for s in p.read_text().splitlines() if s.startswith('{')]
blocks=[]
for v in records(out/'head.log'):
    if 'group_prefill' in v:
        assert v['group_prefill']==4
        blocks.append([])
    if 'rsi_member_layer' in v: blocks[-1].append(v)
rank2=[v for v in records(out/'worker.log') if 'rsi_member_layer' in v]
assert len(blocks)==6 and rank2==[v for b in blocks for v in b]
assert json.loads((out/'capture.json').read_text())['gold_answers']==24
with sqlite3.connect(r.parent.parent/'phases/trace/head.sqlite') as db:
    sql="SELECT s.value,k.gridX,k.gridY,k.gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName WHERE s.value IN ('rsi_batch_begin','rsi_verify_begin','rsi_verify_end','grouped_cp_kernel') ORDER BY k.start"
    grids=[]; verify=False
    for name,x,y,z in db.execute(sql):
        if name=='rsi_batch_begin':grids.append([])
        elif name=='rsi_verify_begin': verify=True
        elif name=='rsi_verify_end': verify=False
        elif verify and y==40:
            assert x%7==0 and z==(x//7+15)//16
            grids[-1].append(x//7)
def stats(data):
    assert [v['rsi_member_layer'] for v in data]==list(range(40))*(len(data)//40)
    base=[sum(v['base'][i] for v in data) for i in range(3)]
    extra=[sum(v['extra'][i] for v in data) for i in range(3)]
    total=sum(base)+sum(extra)
    return dict(verify_layers=len(data),unique_expert_place_visits=sum(v['places'] for v in data),
        second_tiles=sum(v['duplicate_places'] for v in data),first_tile_bytes=base,second_tile_bytes=extra,
        second_tile_shared_expert_bytes=sum(v['extra_shared'] for v in data),total_logical_trellis_bytes=total,second_tile_fraction=sum(extra)/total)
results=[]
for i,block in enumerate(blocks):
    rows=[v['rows'] for v in block]
    results.append(dict(group=i,round_rows=rows[::40],ordinary_round_rows=grids[i][::40],same_shape=rows==grids[i],**stats(block)))
cases={s:stats([v for i in ix for v in blocks[i]]) for s,ix in [('train',(1,2)),('transfer',(4,5))]}
write_json(r.parent/'result.json',dict(cases=cases,groups=results,answers=24,rank_agreement=True,source_scope='Sum over two warm batches per family on each rank. Logical packed bytes for nonempty 16-member tiles; K splits are disjoint. No cache or DRAM counters in this diagnostic.'))
