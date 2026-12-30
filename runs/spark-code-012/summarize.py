"""Summarize only complete pairs and preserve separate workloads and references."""
from pathlib import Path
import json,statistics
r=Path(__file__).parent
def read(p):
    return json.loads(p.read_text())
def aggregate(d):
    decision=read(d/'decision.json')
    arms={}
    comparisons=[]
    for key in ['baseline','candidate']:
        samples=[read(p) for p in sorted(d.glob('*-'+key+'.json'))]
        rows=[row for a in samples for row in a['rows']]
        arms[key]={'samples':len(samples),'answers':len(rows),'goodput':statistics.mean(a['metrics']['goodput_rps'] for a in samples),
                   'elapsed_median':statistics.median(a['metrics']['elapsed_s'] for a in samples),
                   'by_request':{k:{'rounds':[x['speculative']['rounds'] for x in rows if x['id']==k],
                                    'median_e2e':statistics.median(x['e2e_s'] for x in rows if x['id']==k),
                                    'median_ttft':statistics.median(x['ttft_s'] for x in rows if x['id']==k)}
                                 for k in sorted({x['id'] for x in rows})}}
        fingerprints=[[ (x['id'],x['engine']['token_sha'],x['text'],x['usage']['completion_tokens'],
                         x['usage'].get('prompt_tokens'),x['usage'].get('prompt_tokens_details')) for x in a['rows']] for a in samples]
        comparisons.append(fingerprints)
        assert all(not a['faults'] and a['metrics']['quality_pass_rate']==1 for a in samples)
    assert len(comparisons[0])==len(comparisons[1])==5 and comparisons[0]==comparisons[1]
    return dict(arms=arms,decision=decision,all_pairs_equal=True)
obs={}
for d in [r/'api/train',r/'api/validation',r/'api/test',r/'original-test',r/'transcription']:
    if (d/'decision.json').exists():obs[str(d.relative_to(r))]=aggregate(d)
(r/'summary.json').write_text(json.dumps(obs,indent=2)+'\n')
for k,v in obs.items():
    print(k,[(a,round(x['goodput'],4),round(x['elapsed_median'],4)) for a,x in v['arms'].items()],v['decision'].get('mean_gain'),v['decision'].get('heuristic_lower_gain'))
