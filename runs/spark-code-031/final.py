import json
from pathlib import Path
from statistics import mean,median
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
original=read(r.with_name('spark-code-003')/'build/builds.json')['original']
phases=['trace/train','trace/transfer','api','original-audit','clock/train','clock/transfer','parent-audit','zero/train','zero/transfer','stagger/train']
health={}
for name in phases:
    tx=read(r/name/'engine-transaction.json');h=read(r/name/'final-health.json')
    assert tx['phase']=='restored' and h['health']['status']=='ok' and not h['health']['warming']
    for n,role in tx['nodes']:
        assert h['nodes'][n]['lease_released'] and h['nodes'][n]['pid1_sha256']==original[role]
    health[name]=h['time']
results={}
for label,folder in [('training','api/train'),('independent_parent','parent-audit'),('independent_deployed','original-audit')]:
    out=r/folder;dec=read(out/'decision.json');arms={}
    pairs=[]
    for j in range(4):
        pair=[]
        for arm in ('baseline','candidate'):
            sample=read(out/f'{j}-{arm}.json');rows=sample['rows']
            assert len(rows)==4 and not sample['faults'] and all(x['ok'] and x['finish_reason']=='stop' for x in rows)
            pair.append({x['id']:(x['text'],x['usage'],x['engine']['token_sha']) for x in rows})
            arms.setdefault(arm,[]).append(sample)
        assert pair[0]==pair[1]
    rates={k:16/sum(x['metrics']['elapsed_s'] for x in v) for k,v in arms.items()}
    results[label]=dict(arms_goodput=rates,aggregate_ratio=rates['candidate']/rates['baseline'],paired_mean=dec['mean_gain'],gains=dec['relative_gains'],
        median_last_ttft_ms={k:median(max(y['ttft_s'] for y in x['rows']) for x in v)*1000 for k,v in arms.items()},
        median_batch_ms={k:median(x['metrics']['elapsed_s'] for x in v)*1000 for k,v in arms.items()},correct_per_arm=16)
for split in ('train','transfer'):
    assert read(r/'clock'/split/'result.json')['answers_checked']==40
    assert read(r/'zero'/split/'result.json')['answers_checked']==4
assert read(r/'stagger/result.json')['answers']==80
assert read(r/'result.json')['recommended']=='023'
write_json(r/'final.json',dict(recommended='023',deployed='original',api=results,restored=health,
    note='The independent diagnostic cannot override a failed training gate. Natural native clocks use fixed admission. Service burst grouping is observed. All rates use complete quality-passing requests.'))
print(json.dumps(results,indent=2))
