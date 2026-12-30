import json
from pathlib import Path

p=Path(__file__).parent
rows=json.loads((p/'route-profile/profile.json').read_text())
ref=json.loads((p/'experiment-r2/train/0-baseline.json').read_text())
expected={x['id']:x['engine']['token_sha'] for x in ref['rows']}
actual={x['name']:x['token_sha'] for x in rows['head'] if 'reply' in x}
assert expected == actual
by_rank={}
for role,log in rows.items():
    clock=next(r['round_clock_us'] for r in log if 'round_clock_us' in r)
    trace=[r for r in log if 'route_trace' in r]
    # Each of the four prompts fits one chunk, then 13 generation rounds in the profiled lane driver.
    assert len(trace)%40 == 0
    groups=[]
    for i in range(0,len(trace),40):
        g=trace[i:i+40]
        assert [r['layer'] for r in g]==list(range(40)) and len({r['route_trace'] for r in g})==1
        n=g[0]['rows']
        assert [r['rows'] for r in g]==([n]*20+[min(n,128)]*20 if g[0]['route_trace']=='prefill' else [n]*40)
        assert all(0 <= r['new_bytes'] <= r['packed_bytes'] and 1 <= r['unique'] <= min(385, 6*r['rows']+1) for r in g)
        groups.append({'phase':g[0]['route_trace'],'rows':g[0]['rows'],
                       'layer_experts':sum(r['unique'] for r in g),
                       'packed_bytes':sum(r['packed_bytes'] for r in g),
                       'new_bytes':sum(r['new_bytes'] for r in g)})
    assert [g['rows'] for g in groups if g['phase']=='prefill']==[x['usage']['prompt_tokens'] for x in ref['rows']]
    assert len([g for g in groups if g['phase']=='decode'])==clock['rounds']
    totals={ph:{k:sum(x[k] for x in groups if x['phase']==ph) for k in ['packed_bytes','new_bytes','layer_experts']} for ph in ('prefill','decode')}
    by_rank[role]={'groups':groups,'totals':totals}
assert by_rank['head']==by_rank['worker']
(p/'route-summary.json').write_text(json.dumps({'token_sha':actual,'ranks':by_rank},indent=2)+'\n')
print(json.dumps(by_rank['head']['totals']))
