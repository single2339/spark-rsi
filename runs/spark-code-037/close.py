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
    d=read(folder/'decision.json')
    secs=[0.,0.]
    gains=[]
    mismatches=[]
    for j in range(4):
        samples=[read(folder/f'{j}-{arm}.json') for arm in ('baseline','candidate')]
        ref,trial=map(sig,samples)
        assert len(ref)==4 and ref.keys()==trial.keys()
        assert all(v[-1]=='stop' for v in (*ref.values(),*trial.values()))
        for key in ref:
            if ref[key]!=trial[key]:
                mismatches.append(dict(repeat=j,task=key,baseline_sha=ref[key][2],candidate_sha=trial[key][2],baseline_text=ref[key][0],candidate_text=trial[key][0]))
        times=[x['metrics']['elapsed_s'] for x in samples]
        gains.append(times[0]/times[1]-1)
        for i,t in enumerate(times):secs[i]+=t
    if mismatches:
        assert not d['accept']
    return dict(rps=[16/t for t in secs],ratio=secs[0]/secs[1],gains=gains,mean=sum(gains)/len(gains),accept=d['accept'],matched=16-len(mismatches),mismatches=mismatches,reason=d['reason'])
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
# A candidate may only be retained after direct original token parity is also verified.
eligible=eligible and stages['independent_deployed']['accept']

activation={}
for label in ('api','original-audit'):
    events=[json.loads(s) for s in (r/label/'kernel-dispatch.jsonl').read_text().splitlines()]
    used=[]
    for e in events:
        ranks=e['ranks']
        if all(ranks[role][0].split()[0]==meta['candidate'][role] for role in ('head','worker')):
            flags=[ranks[role][-1]=='rsi stock-layout gate64' for role in ('head','worker')]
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
    pkg=Path('domains/spark/patches/native-stock-layout-gate64')
    if not pkg.exists():
        shutil.copytree(r/'service',pkg)
        shutil.copyfile(Path(read(r/'parent.json')['package'])/'profile.json',pkg/'profile.json')
    assert hashlib.sha256((pkg/'candidate.patch').read_bytes()).hexdigest()==meta['patch_sha256']
write_json(r/'final.json',dict(recommended='037' if eligible else read(r/'parent.json')['version'],deployed='original',service=stages,rollback=health,observed_merged=activation))
print({k:(v['ratio'],v['mean']) for k,v in stages.items()})
