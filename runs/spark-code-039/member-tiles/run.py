"""Count live 16-member weight tiles and verify that target row counts match the timeline."""
import json
import sqlite3
import sys
from pathlib import Path
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p): return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
digest=read(r/'trace-build.json')['sha256']
cases={}
for split,source,group in [('train',read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4],0)]:
    out=r/split
    if not (out/'final-health.json').exists():
        replay(cfg,profile,digest,[{k:q[k] for k in ('name','prompt','max_tokens')} for q in source],out)
    ranks={}
    for rank in ('head','worker'):
        def rows(label):
            key='"'+label+'":'
            return [json.loads(s[s.index('{'):]) for s in (out/(rank+'.log')).read_text().splitlines() if key in s]
        data=rows('rsi_member_layer')
        assert data and [d['rsi_member_layer'] for d in data]==list(range(40))*(len(data)//40)
        if rank=='head':
            actual=rows('reply')
            assert len(actual)==4 and {x['name']:x['reply'] for x in actual}=={x['name']:x['oracle'] for x in source} and all(x['reason']=='stop' for x in actual)
        ranks[rank]=data
    assert ranks['head']==ranks['worker']
    data=ranks['head']
    # Check the measured replay has the same target work as the uninstrumented scheduler under CUDA trace.
    with sqlite3.connect(r.parent/'phases/trace/head.sqlite') as db:
        sel="SELECT k.start,s.value,k.gridX,k.gridY,k.gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName WHERE s.value IN ('rsi_batch_begin','rsi_verify_begin','rsi_verify_end','grouped_cp_kernel') ORDER BY k.start"
        batch=-1; verify=False; grid_rows=[]
        for _,name,x,y,z in db.execute(sel):
            if name=='rsi_batch_begin': batch+=1
            elif name=='rsi_verify_begin': verify=True
            elif name=='rsi_verify_end': verify=False
            elif batch==group and verify and y==40:
                assert x%7==0 and z==(x//7+15)//16
                grid_rows.append(x//7)
    assert [x['rows'] for x in data]==grid_rows
    base=[sum(x['base'][i] for x in data) for i in range(3)]
    extra=[sum(x['extra'][i] for x in data) for i in range(3)]
    total=sum(base)+sum(extra)
    cases[split]=dict(round_rows=grid_rows[::40],layer_invocations=len(data),rank_agreement=True,answers=4,
        unique_expert_place_visits=sum(x['places'] for x in data),second_tiles=sum(x['duplicate_places'] for x in data),
        first_tile_bytes=base,second_tile_bytes=extra,second_tile_shared_expert_bytes=sum(x['extra_shared'] for x in data),
        total_logical_trellis_bytes=total,second_tile_fraction=sum(extra)/total)
write_json(r/'cold-result.json',dict(cases=cases,scope='Per rank. Logical compressed weight bytes for active 16-member tiles and disjoint K splits. Physical cache traffic was not sampled by this probe.'))
