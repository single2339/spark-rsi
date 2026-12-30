"""Decide on the frozen candidate; check answers, hashes and rollback before reporting."""
import hashlib,json,shutil
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
def sig(s):
    assert not s['faults'] and len(s['rows'])==4
    assert s['metrics']['quality_pass_rate']==s['metrics']['slo_pass_rate']==1
    return {x['id']:(x['text'],x['usage'],x['engine']['token_sha'],x['finish_reason']) for x in s['rows'] if x['ok']}
def paired(folder):
    d=read(folder/'decision.json');secs=[0,0]
    for j in range(4):
        samples=[read(folder/f'{j}-{a}.json') for a in ('baseline','candidate')]
        signatures=[sig(x) for x in samples]
        assert len(signatures[0])==4 and signatures[0]==signatures[1] and all(v[-1]=='stop' for v in signatures[0].values())
        for i,x in enumerate(samples):secs[i]+=x['metrics']['elapsed_s']
    return dict(rps=[16/s for s in secs],ratio=secs[0]/secs[1],gains=d['relative_gains'],mean=d['mean_gain'],accept=d['accept'])
meta=read(r/'build/builds.json')
assert hashlib.sha256((r/'service/candidate.patch').read_bytes()).hexdigest()==meta['patch_sha256']
state=read(r/'api/decision.json')
assert state['status']=='restored'
assert sig(read(r/'api/regression-parent.json'))==sig(read(r/'api/regression-candidate.json'))
stages={n:paired(r/'api'/n) for n in ('train','validation','test') if (r/'api'/n/'decision.json').exists()}
eligible=state['recommended']=='candidate'
assert eligible==(len(stages)==3 and all(s['accept'] for s in stages.values()))
if 'test' not in stages:stages['independent_parent']=paired(r/'parent-audit')
stages['independent_deployed']=paired(r/'original-audit')
activation={}
for label in ('api','original-audit'):
    events=[json.loads(s) for s in (r/label/'kernel-dispatch.jsonl').read_text().splitlines()]
    used=[]
    for e in events:
        ranks=e['ranks']
        if all(ranks[role][0].split()[0]==meta['candidate'][role] for role in ('head','worker')):
            flags=[ranks[role][-1]=='rsi grouped prompt wq_b' for role in ('head','worker')]
            assert flags[0]==flags[1]
            if flags[0]:used.append(e['tasks'])
    assert used
    activation[label]=used
health={}
for txp in r.rglob('engine-transaction.json'):
    h=read(txp.parent/'final-health.json');tx=read(txp)
    assert tx['phase']=='restored' and h['health']['status']=='ok' and not h['health']['warming']
    for n,role in tx['nodes']:
        assert h['nodes'][n]['pid1_sha256']==meta['original'][role] and h['nodes'][n]['lease_released']
    health[str(txp.parent.relative_to(r))]=h['time']
if eligible:
    pkg=Path('domains/spark/patches/grouped-prompt-query-projection')
    if not pkg.exists():
        shutil.copytree(r/'service',pkg)
        shutil.copyfile('domains/spark/patches/grouped-gather-adaptive-draft/profile.json',pkg/'profile.json')
    assert hashlib.sha256((pkg/'candidate.patch').read_bytes()).hexdigest()==meta['patch_sha256']
write_json(r/'final.json',dict(recommended='033' if eligible else '023',deployed='original',service=stages,rollback=health,observed_merged=activation))
print({k:(v['ratio'],v['mean']) for k,v in stages.items()})
