"""Check timed pairs, frozen quality checks and both ranks' restoration journals."""
import hashlib
import json
from pathlib import Path
from statistics import median

from spark_rsi.evolve import write_json

r = Path(__file__).parent
def read(p):
    return json.loads(p.read_text())

def signature(rows):
    assert len(rows) == 4 and all(x['ok'] and x['finish_reason'] == 'stop' for x in rows)
    return {x['id']: (x['text'], x['usage'], x['engine']['token_sha']) for x in rows}

def compare(folder):
    d = read(folder/'decision.json')
    samples = {a: [read(folder/f'{i}-{a}.json') for i in range(4)] for a in ('baseline','candidate')}
    for p,c in zip(*samples.values()):
        assert signature(p['rows']) == signature(c['rows'])
        for x in (p,c):
            assert not x['faults'] and x['metrics']['quality_pass_rate'] == x['metrics']['slo_pass_rate'] == 1
    rps = {a:16/sum(x['metrics']['elapsed_s'] for x in s) for a,s in samples.items()}
    return dict(rps=rps, ratio=rps['candidate']/rps['baseline'], paired_mean=d['mean_gain'],
                pairs=d['relative_gains'], correct_per_arm=16,
                median_ms={a:1000*median(x['metrics']['elapsed_s'] for x in s) for a,s in samples.items()})

decision = read(r/'api/decision.json')
assert decision['status'] == 'restored' and decision['recommended'] == 'parent'
build = read(r/'build/builds.json')
assert hashlib.sha256((r/'service/candidate.patch').read_bytes()).hexdigest() == build['patch_sha256']
assert signature(read(r/'api/regression-candidate.json')['rows']) == signature(read(r/'api/regression-parent.json')['rows'])
assert all(not read(p)['ok'] for p in (r/'api').glob('previous-quality-*.json'))
for split in ('validation','test'):
    signature(read(r/f'original-quality-{split}.json'))
for family in ('clock','shared'):
    for split in ('train','transfer'):
        assert read(r/family/split/'result.json')['answers'] == 88
results = {f:compare(r/f) for f in ('api/train','api/validation','parent-audit','original-audit')}
health = {}
for txfile in sorted(r.rglob('engine-transaction.json')):
    folder = txfile.parent
    tx = read(txfile)
    h = read(folder/'final-health.json')
    assert tx['phase'] == 'restored' and h['health']['status'] == 'ok' and not h['health']['warming']
    for n,role in tx['nodes']:
        assert h['nodes'][n]['lease_released'] and h['nodes'][n]['pid1_sha256'] == build['original'][role]
    health[str(folder.relative_to(r))] = h['time']
wide = {}
for split in ('train','transfer'):
    x = read(r/'wide'/split/'result.json')
    assert x['answers'] == 40
    wide[split] = x['means']
write_json(r/'final.json',dict(recommended='023',deployed='original',service=results,wide_diagnostic=wide,
                               rollback=health,training_budget_ms=read(r/'traffic-floor.json')['goal_ms']))
print(json.dumps(results,indent=2))
