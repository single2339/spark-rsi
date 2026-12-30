import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(x):return json.loads(x.read_text())
out={}
for split in ('train','validation','test'):
    directory=r/('independent' if split=='test' else 'development')
    out[split]={}
    for arm in (('original','035','copy','stride') if split=='test' else ('035','copy','stride')):
        results=[read(directory/f'{split}-{i}-{arm}.json') for i in range(4)]
        sets=[{k:row[k] for k in ('id','finish_reason','usage','text')} | {'sha':row['engine']['token_sha']} for x in results for row in x['rows']]
        assert all(len(x['rows'])==4 and x['metrics']['quality_pass_rate']==1 and x['metrics']['slo_pass_rate']==1 for x in results)
        assert all(s['finish_reason']=='stop' and s['sha'] and s['usage']['prompt_tokens_details']['cached_tokens']==0 for s in sets)
        vals=[x['metrics']['elapsed_s'] for x in results]
        out[split][arm]=dict(goodput=16/sum(vals),batch_ms=1000*sum(vals)/4,
            token_count=sum(s['usage']['completion_tokens'] for s in sets),
            dispatch=[[g['requests'] for g in x['prefill_groups']] if 'prefill_groups' in x else None for x in results],
            mean_p95_ttft_ms=sum(x['metrics']['p95_ttft_s'] for x in results)*250)
health=read(r/'independent/final-health.json')
hashes=read(r/'arm-hashes.json')['original']
cfg=read(Path('domains/spark/engine-config.json'))
assert health['health']['status']=='ok'
for host,role in zip(cfg['hosts'],('head','worker'),strict=True):
    node=health['nodes'][host]
    assert node['running'] and node['lease_released'] and not node['maintenance_marker'] and node['pid1_sha256']==hashes[role]
write_json(r/'service-summary.json',out)
for key,rows in out.items():
    print(key,[(arm,round(spec['goodput'],4)) for arm,spec in rows.items()])
