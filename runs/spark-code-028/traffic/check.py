from pathlib import Path
from statistics import mean
import json,sys
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
ref=r.parent/'train'
protocol=read(ref/'protocol.json');cfg=read('domains/spark/engine-config.json')
traffic=read('runs/spark-code-026/traffic.json')['rows']['ideal']
byte_count=traffic['expert_bytes']+traffic['dense_bytes_per_rank'][0]
budget=read('runs/spark-code-024/oracle/result.json')['target_ms']
binary=read(r/'trace-build.json')['sha256']
write_json(r/'protocol.json',dict(mask_source='runs/spark-code-026/access.json#ideal',byte_count=byte_count,expected_research_rows=239,target_ms=budget,carrier_requests=protocol['requests'],arms=[1,40,1,40,40,1,40,1,1,40],warmup=2,binary=binary,calculation='Synthetic all-address scan of packed payloads, excluding scales, activations, arithmetic, collectives and API. Compares one launch for all layers with forty layer-ordered launches. Per-warp checksum arrays must match across all repetitions on the same rank.'))
out=r/'measure'
if not (out/'head.log').exists():replay(cfg,protocol['profile'],binary,protocol['requests'],out)
result={}
for role in ['head','worker']:
    data=[json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
    passes=[v for v in data if 'traffic_pass' in v]
    assert [x['launches'] for x in passes]==[1,40,1,40,40,1,40,1,1,40]
    assert [x['traffic_pass'] for x in passes]==list(range(10))
    assert all(x['bytes']==byte_count and x['ms']>0 and x['checksums']==256*x['segments'] for x in passes)
    by={}
    for arm in (1,40):
        times=[x['ms'] for x in passes[2:] if x['launches']==arm]
        average=mean(times)
        by[str(arm)]=dict(ms=average,runs_ms=times,gb_s=byte_count/(average*1e6),remaining_ms_in_fivefold_budget=budget-average)
    result[role]=by
    if role=='head':
        def replies(data):return {x['name']:(x['reply'],x['token_sha'],x['reason']) for x in data if 'reply' in x}
        truth=replies(read(ref/'profile.json')['head'])
        assert len(truth)==4 and replies(data)==truth and all(x[2]=='stop' for x in truth.values())
h=read(out/'final-health.json');assert h['health']['status']=='ok' and not h['health']['warming'] and all(v['lease_released'] for v in h['nodes'].values())
write_json(r/'result.json',dict(ranks=result,bytes_per_rank=byte_count,reference_budget_ms=budget,carrier_answers_exact=4))
print(result,flush=True)
