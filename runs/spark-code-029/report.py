from pathlib import Path
from statistics import mean
import hashlib,json,shutil
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
state=read(r/'api/decision.json')
assert state['status']=='restored'
def result(folder):
    d=read(folder/'decision.json'); arms=[[read(folder/f'{n}-{kind}.json') for n in range(4)] for kind in ('baseline','candidate')]
    counts=[sum(round(s['metrics']['slo_pass_rate']*len(s['rows'])) for s in arm) for arm in arms]
    rps=[count/sum(s['metrics']['elapsed_s'] for s in arm) for count,arm in zip(counts,arms)]
    def signature(sample):
        assert not sample['faults'] and all(row['finish_reason']=='stop' for row in sample['rows'])
        return {row['id']:(row['engine']['token_sha'],row['usage'],row['text']) for row in sample['rows']}
    equal=[signature(x)==signature(y) for x,y in zip(*arms)]
    if d['accept']:assert all(equal)
    failures=[[row['id'] for sample in arm for row in sample['rows'] if not row['ok']] for arm in arms]
    return dict(slo_correct_counts=counts,all_outputs_matched=all(equal),incorrect=failures,reason=d['reason'],goodput_rps=rps,total_ratio=rps[1]/rps[0],paired_mean=d.get('mean_gain'),paired=d.get('relative_gains'),accept=d['accept'])
groups={s:result(r/'api'/s) for s in ('train','validation','test') if (r/'api'/s/'decision.json').exists()}
groups['original']=result(r/'original-audit-diagnostic')
assert read(r/'original-audit-diagnostic/protocol.json')['version']=='029'
recommended='029' if state['recommended']=='candidate' and read(r/'prequalification.json')['eligible'] else '023'
if recommended=='029':
    out=Path('domains/spark/patches/stop-bounded-drafts')
    if not out.exists():
        shutil.copytree(r/'service',out)
        shutil.copyfile('domains/spark/patches/grouped-gather-adaptive-draft/profile.json',out/'profile.json')
    assert hashlib.sha256((out/'candidate.patch').read_bytes()).hexdigest()==read(r/'build/builds.json')['patch_sha256']
for f in (r/'api',r/'original-audit-diagnostic'):
    tx=read(f/'engine-transaction.json');h=read(f/'final-health.json')
    assert tx['phase']=='restored' and h['health']['status']=='ok' and not h['health']['warming']
    original=read('runs/spark-code-003/build/builds.json')['original']
    assert all(h['nodes'][n]['lease_released'] and h['nodes'][n]['pid1_sha256']==original[role] for n,role in tx['nodes'])
write_json(r/'result.json',dict(recommended=recommended,deployed='original',reports=groups))
print(recommended,[(k,v['paired_mean'],v['total_ratio']) for k,v in groups.items()])
