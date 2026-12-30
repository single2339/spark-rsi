from pathlib import Path
import json,statistics,sys
r=Path(__file__).parent
def load(p): return json.loads(p.read_text())
def grade(path):
    result={}
    arms={}
    for label in ('baseline','candidate'):
        runs=[load(path/f'{i}-{label}.json') for i in range(4)]
        assert all(not sample['faults'] and all(sample['metrics'][k]==1 for k in ('slo_pass_rate','quality_pass_rate')) for sample in runs)
        arms[label]=runs
        result[label]={k:statistics.mean(x['metrics'][k] for x in runs) for k in ('goodput_rps','output_tps','p95_ttft_s','p95_e2e_s')}
        result[label]['requests']=sum(len(s['rows']) for s in runs)
        result[label]['output_tokens']=sum(row['usage']['completion_tokens'] for s in runs for row in s['rows'])
    def signature(row):
        u=row['usage']
        return (row['text'],row['finish_reason'],u['prompt_tokens'],u['completion_tokens'],u['prompt_tokens_details']['cached_tokens'],row['engine']['token_sha'])
    for a,b in zip(arms['baseline'],arms['candidate']):
        assert {row['id']:signature(row) for row in a['rows']}=={row['id']:signature(row) for row in b['rows']}
    result['paired_gain']=load(path/'decision.json')['mean_gain']
    result['lower_gain']=load(path/'decision.json')['heuristic_lower_gain']
    return result
name=sys.argv[1]
x=({split:grade(r/'api-r3'/split) for split in ('train','validation','test')} if name=='api-r3' else {'test':grade(r/name)})
(r/name/'summary.json').write_text(json.dumps(x,indent=2)+'\n')
print(json.dumps(x,indent=1))
