"""Verify the measured package and the restoration evidence before retaining a new reference."""
import hashlib,json
from pathlib import Path
r=Path(__file__).parent
def read(p):return json.loads(p.read_text())
d=read(r/'api/decision.json')
m=read(r/'build/builds.json')
assert d['status']=='restored' and m['patch_sha256']==hashlib.sha256((r/'service/candidate.patch').read_bytes()).hexdigest()
for name in ('api','original-test')+(('parent-test',) if (r/'parent-test').exists() else ()):
    health=read(r/name/'final-health.json')
    tx=read(r/name/'engine-transaction.json')
    assert tx['phase']=='restored' and health['health']['status']=='ok' and not health['health']['warming']
    for host,role in tx['nodes']:
        node=health['nodes'][host]
        assert node['running'] and node['lease_released'] and node['pid1_sha256']==m['original'][role]
e=read(r/'dispatch.json')
assert all(e[role]['binary']==digest and 'short gate tile=16' in e[role]['gate'] and '":8' in e[role]['draft'] for role,digest in m['candidate'].items())
for arm in ('candidate','parent'):
    sample=read(r/f'api/regression-{arm}.json');assert not sample['faults'] and sample['metrics']['quality_pass_rate']==1
p=read(r/'results.json')
test=read(r/'workloads.json')['test']
if d['recommended']=='candidate':
    assert all(d[key]['accept'] and p['api/'+key]['equal_outputs_and_cache'] for key in ('train','validation','test'))
    assert p['original-test']['decision']['accept']
assert p['original-test']['equal_outputs_and_cache']
print(d['recommended'],len(test),m['patch_sha256'])
