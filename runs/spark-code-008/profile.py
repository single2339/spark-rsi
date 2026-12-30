import json
from pathlib import Path
from spark_rsi.engine_code import pair_lock,phase_profile
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(p): return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
ref=read('runs/spark-code-006/routes-16/profile.json')
gold={t['name']:t['reply'] for t in ref['head'] if 'reply' in t}
settings=read('runs/spark-code-006/routes-16/protocol.json')['profile']
tasks=read('runs/spark-code-006/workloads.json')['train']
out=r/'paired-read'
with pair_lock():
    phase_profile(cfg,tasks,settings,out,read(r/'trace-build.json')['sha256'],expert_markers=False)
raw=read(out/'profile.json')
assert {t['name']:t['reply'] for t in raw['head'] if 'reply' in t}==gold
summary={}
for role in ('head','worker'):
    records=[x for x in raw[role] if 'read_layer' in x]
    logical=[t for t in ref[role] if 'decode_route' in t]
    assert len(records)==len(logical)==520
    for a,b in zip(records, logical):
        assert (a['read_layer'],a['rows'],a['bytes'])==(b['decode_route'],b['rows'],b['gate_up']+b['down'])
        assert min(a[k] for k in ('expert_ms','read1_ms','read2_ms','segments')) > 0
    assert len({x['digest'] for x in records})>20
    totals={k:sum(x[k] for x in records) for k in ('bytes','expert_ms','read1_ms','read2_ms')}
    summary[role]={**totals, 'layers':len(records), 'read1_GBps':totals['bytes']/totals['read1_ms']/1e6,
                   'read2_GBps':totals['bytes']/totals['read2_ms']/1e6,'read_vs_experts':totals['read1_ms']/totals['expert_ms']}
write_json(out/'summary.json',summary)
print(summary)
