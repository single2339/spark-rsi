"""Summarize service gains separately from matched-dispatch diagnostics."""
import json,statistics
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent;read=lambda p:json.loads(p.read_text())
final=read(r/'final.json');out={}
for split in ('train','validation','test'):
    d=r/('independent' if split=='test' else 'development')
    gate=read(d/'results.json')[split]['035-vs-reuse']
    summary={}
    for arm in (['035','reuse','original'] if split=='test' else ['035','reuse']):
        runs=[read(d/f'{split}-{i}-{arm}.json') for i in range(4)]
        for sample in runs:
            assert len(sample['rows'])==4 and not sample['faults']
            assert sample['metrics']['quality_pass_rate']==sample['metrics']['slo_pass_rate']==1
            assert all(v['finish_reason']=='stop' and v['engine']['token_sha'] and v['usage']['prompt_tokens_details']['cached_tokens']==0 for v in sample['rows'])
        summary[arm]=dict(goodput=16/sum(v['metrics']['elapsed_s'] for v in runs),
                          batches=[[x['requests'] for x in v.get('prefill_groups',[])] for v in runs],
                          mean_p95_ttft_ms=1000*statistics.mean(v['metrics']['p95_ttft_s'] for v in runs))
    keep=[i for i in range(4) if all(summary[a]['batches'][i]==[4] for a in ('035','reuse'))]
    out[split]=dict(arms=summary,gate=gate['accept'],exact=gate['signature_match'],paired_mean=gate['mean_gain'],gains=gate['relative_gains'],
                    paired_full_groups=keep,full_group_paired_mean=statistics.mean(gate['relative_gains'][i] for i in keep) if keep else None)
test=out['test']['arms'];org=test['original']['goodput']
write_json(r/'summary.json',dict(recommended=final['recommended'],deployed=final['deployed'],splits=out,original_rps=org,current_ratio=test['035']['goodput']/org,candidate_ratio=test['reuse']['goodput']/org,fivefold_rps=5*org))
