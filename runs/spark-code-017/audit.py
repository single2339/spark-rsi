from pathlib import Path
import json,statistics
r=Path(__file__).parent
def read(p):return json.loads(p.read_text())
out={}
for name in ['wide-validation','api/train','api/validation','api/test','parent-test','original-test']:
 p=r/name
 if not (p/'decision.json').exists():continue
 arms={}
 fingerprints={}
 for arm in ['baseline','candidate']:
    batches=[read(x) for x in sorted(p.glob('*-'+arm+'.json'))]
    assert len(batches)==5
    fingerprints[arm]=[]
    for sample in batches:
        assert not sample['faults'] and sample['metrics']['quality_pass_rate']==sample['metrics']['slo_pass_rate']==1
        fingerprints[arm].append([(a['id'],a['usage']['prompt_tokens'],a['usage']['prompt_tokens_details']['cached_tokens'],a['finish_reason'],a['text'],a['usage']['completion_tokens'],a['engine']['token_sha']) for a in sample['rows']])
    arms[arm]=dict(answers=sum(len(x['rows']) for x in batches),output_tokens=sum(a['usage']['completion_tokens'] for x in batches for a in x['rows']),
       goodput=statistics.mean(s['metrics']['goodput_rps'] for s in batches),median_elapsed_s=statistics.median(s['metrics']['elapsed_s'] for s in batches),
       median_all_first_tokens_s=statistics.median(max(a['ttft_s'] for a in s['rows']) for s in batches))
 assert fingerprints['baseline']==fingerprints['candidate']
 out[name]=dict(decision=read(p/'decision.json'),arms=arms,equal_outputs_and_cache=True)
(r/'service-results.json').write_text(json.dumps(out,indent=2)+'\n')
for name,x in out.items():
 print(name,round(x['decision'].get('mean_gain',0)*100,3),round(x['decision'].get('heuristic_lower_gain',0)*100,3),x['arms'])
