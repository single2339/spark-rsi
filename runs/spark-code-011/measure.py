import json
from pathlib import Path
from spark_rsi.engine_code import pair_lock,phase_profile
from spark_rsi.evolve import write_json
root=Path(__file__).parent
def load(p):return json.loads(Path(p).read_text())
cfg=load('domains/spark/engine-config.json');ref=load('runs/spark-code-006/routes-16/profile.json')
tasks=load('runs/spark-code-010/workloads.json')['train']
with pair_lock():
    phase_profile(cfg,tasks,load('runs/spark-code-006/routes-16/protocol.json')['profile'],
                  root/'replay',load(root/'trace-build.json')['sha256'],expert_markers=False)
raw=load(root/'replay/profile.json')
def replies(rows):return {x['name']:x['reply'] for x in rows if 'reply' in x}
assert len(replies(ref['head']))==4 and replies(ref['head'])==replies(raw['head'])
report={}
for role in ['head','worker']:
    layers=[x for x in raw[role] if 'cache_layer' in x]
    expected=[x for x in ref[role] if 'decode_route' in x]
    assert len(layers)==len(expected)==520
    sums=dict(natural=0.0,swept=0.0,warm=0.0)
    compared=0
    by_round=[]
    for i,(a,b) in enumerate(zip(layers,expected)):
        li=a['cache_layer']
        assert li==b['decode_route']==i%40 and a['rows']==b['rows']
        assert a['words']==5120*a['rows'] and a['differences']==0 and min(a['ms'])>0
        w=[x for j,x in enumerate(a['ms']) if (j in (1,2)) != (li%2==1)]
        c=[x for j,x in enumerate(a['ms']) if (j in (1,2)) == (li%2==1)]
        pair=dict(natural=a['natural_ms'],warm=sum(w)/2,swept=sum(c)/2)
        if li==0:by_round.append(dict(natural=0.,warm=0.,swept=0.))
        for k,v in pair.items():
            sums[k]+=v;by_round[-1][k]+=v
        compared+=a['words']*4
    report[role]=dict(ms=sums,rounds=by_round,compared_words=compared,warm_over_swept=sums['warm']/sums['swept'])
write_json(root/'replay/summary.json',report)
print({k:x['ms'] for k,x in report.items()})
