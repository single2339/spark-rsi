"""Recompute ratios and coverage from raw completed requests and recheck both ranks."""
import json
from pathlib import Path
from statistics import mean
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
result=read(r/'final.json')
arms=read(r/'arm-hashes.json')
evidence={}
for name,splits in [('development',['train','validation']),('independent',['test'])]:
    out=r/name
    tx=read(out/'engine-transaction.json'); health=read(out/'final-health.json')
    assert tx['phase']=='restored' and health['health']['status']=='ok' and not health['health']['warming']
    for host,role in tx['nodes']:
        n=health['nodes'][host]
        assert n['lease_released'] and n['pid1_sha256']==arms['original'][role]
    for split in splits:
        labels=['035','serial','parallel']+(['original'] if split=='test' else [])
        table={}
        for label in labels:
            batches=[read(out/f'{split}-{i}-{label}.json') for i in range(4)]
            assert all(not x['faults'] and x['metrics']['slo_pass_rate']==1 and x['metrics']['quality_pass_rate']==1 for x in batches)
            assert all(row['finish_reason']=='stop' for x in batches for row in x['rows'])
            elapsed=[x['metrics']['elapsed_s'] for x in batches]
            groups=[x.get('prefill_groups',[]) for x in batches]
            table[label]=dict(rps=16/sum(elapsed), elapsed_ms=1000*mean(elapsed),last_first_content_ms=1000*mean(max(row['ttft_s'] for row in x['rows']) for x in batches),completed=16,recorded_groups=groups,
                per_batch_output_tokens=[sum(rr['usage']['completion_tokens'] for rr in x['rows']) for x in batches])
        evidence[split]=table
traces={}
for label in ('serial','parallel'):
    unique={}
    for out in (r/'development',r/'independent'):
        for p in sorted(out.glob('events-*-'+label+'.json')):
            # Repeated arms can reuse the same process and hence the same one-shot timing.
            events=read(p)
            unique[json.dumps(events,sort_keys=True)]=events
    traces[label]={}
    for rank in ('head','worker'):
        vals=[v[rank] for v in unique.values()]
        assert all(v['layers']==40 and 0<=v['overlap_ms']<=min(v['expert_a_ms'],v['trunk_b_ms'])+.001 for v in vals)
        if label=='serial': assert all(v['overlap_ms']==0 for v in vals)
        traces[label][rank]=dict(distinct_primer_traces=len(vals),**{k:mean(v[k] for v in vals) for k in ('expert_a_ms','trunk_b_ms','overlap_ms')},
            sum_of_interval_unions_ms=mean(v['expert_a_ms']+v['trunk_b_ms']-v['overlap_ms'] for v in vals))
test=evidence['test']
write_json(r/'audit.json',dict(performance=evidence,primer_intervals=traces,raw_independent_ratio_035=test['035']['rps']/test['original']['rps'],raw_independent_ratio_parallel=test['parallel']['rps']/test['original']['rps'],elapsed_target_fivefold_ms=test['original']['elapsed_ms']/5,
    note='Each row is one ordinary four-FIFO-prompt finite batch, paired four ways. Primer interval union includes GPU waiting. The independent grade and full-token parity determine whether raw throughput is comparable.'))
