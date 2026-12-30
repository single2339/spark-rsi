from pathlib import Path
import statistics,json
r=Path(__file__).parent
def read(path):return json.loads(path.read_text())
def audit(p):
    expected=None;result={}
    for arm in ('baseline','candidate'):
        docs=[read(f) for f in sorted(p.glob('*-'+arm+'.json'))]
        assert len(docs)==5
        result[arm]={'outputs':0,'completion_tokens':0}
        for d in docs:
            assert not d['faults'] and all(d['metrics'][k]==1 for k in ('slo_pass_rate','quality_pass_rate'))
            sig={x['id']:(x['text'],x['finish_reason'],x['usage'],x['engine']['token_sha']) for x in d['rows']}
            assert len(sig)==4 and all(a[1]=='stop' and a[-1] for a in sig.values())
            expected=expected or sig
            assert sig==expected
            result[arm]['outputs']+=len(sig)
            result[arm]['completion_tokens']+=sum(x[2]['completion_tokens'] for x in sig.values())
        for metric in ('goodput_rps','p95_e2e_s','p95_ttft_s'):
            result[arm][metric]=statistics.mean(d['metrics'][metric] for d in docs)
    result['gain']=read(p/'decision.json')['mean_gain']
    return result
status=read(r/'api/decision.json')
assert status['status']=='restored'
for label in ('candidate','parent'):
    assert read(r/f'api/regression-{label}.json')['metrics']['quality_pass_rate']==1
results={s:audit(r/'api'/s) for s in ['train','validation','test'] if s in status}
split='test' if status['recommended']=='candidate' else 'train'
results['original-'+split]=audit(r/('original-'+split))
for stage in ('api','full/measure','ncu/measure','replay','original-'+split,'candidate-counters/measure'):
    d=read(r/stage/'final-health.json')
    assert d['health']['status']=='ok' and not d['health']['warming']
    assert all(n['running'] and n['lease_released'] and not n['maintenance_marker'] and
               n['profile']=={'parallel':8,'drafts':1,'graphs':1} for n in d['nodes'].values())
(r/'audit.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
