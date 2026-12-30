"""Budget one alternative against the actual linear target rows dispatched on both ranks."""
import sys, subprocess
from pathlib import Path
from spark_rsi.engine_code import pair_lock,phase_profile
from spark_rsi.evolve import write_json
r=Path(__file__).parent
sys.path.insert(0,str(r.parent))
from evaluate import read,examples,prefix,choose,score,gains

cfg=read('domains/spark/engine-config.json')
params=read('runs/spark-code-014/profile.json')
binary=read(r/'trace-build.json')['sha256']
work=read('runs/spark-code-020/workloads.json')
splits={'train':work['train'],'research':read(r.parent/'research.json'),'independent':work['test'],'transfer':read('runs/spark-code-014/workloads.json')['validation']}
for name in sys.argv[1:] or splits:
    out=r/name
    if not (out/'profile.json').exists():
        try:
            with pair_lock():phase_profile(cfg,splits[name],params,out,binary,expert_markers=False)
        finally:
            if (out/'engine-transaction.json').exists():
                subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-021/verified/'+name],check=True)
    assert read(out/'final-health.json')['health']['status']=='ok'
    p=read(out/'profile.json')
    table=[]
    for role in ['head','worker']:
        windows=[x for x in p[role] if 'verified_slot' in x]
        table.append({(x['verified_slot'],x['q0']):x['ids'] for x in windows})
        assert len(windows)==len(table[-1])
    assert table[0]==table[1]
    raw=examples(out,r.parent/name)
    data=[];unmatched=[]
    for v in raw:
        ids=table[0].get((v['slot'],v['q0']))
        if ids is None:
            unmatched.append((v['slot'],v['q0']))
            continue
        n=len(ids)-1
        if n==0:continue
        # TensorFold may replace part of the neural draft with its own history
        # lookup. A native fork is available only along an identical main prefix.
        v['primary_path']=ids[1:]
        same=prefix(v['native'],v['primary_path'])
        v['matched_native_width']=same
        v['gold']=v['gold'][:n+1]
        v['primary']=prefix(v['primary_path'],v['gold'])
        v['forks']=v['forks'][:same]
        for f in v['forks']:f['alternate']=f['alternate'][:n]
        data.append(v)
    # Every actual nontrivial target window must have a corresponding native proposal.
    assert len(data)==sum(len(ids)>1 for ids in table[0].values())
    assert data
    eligible=[v for v in data if v['forks']]
    policy=choose(eligible) if name=='train' else read(r/'train/result.json')['policy']
    bounds=[max((gains(v,f,8) for f in v['forks']),key=lambda g:(g[1],g[0])) for v in eligible]
    native=sum(v['primary'] for v in data)
    # Counters can include predictions beyond EOS during verification; report both.
    counts=[x for x in p['head'] if 'reply' in x]
    result=dict(unsubmitted=unmatched,policy=policy,policy_result=score(eligible,policy),starts=len(data),primary_accepted=native,eligible=len(eligible),mixed_primary=sum(v['matched_native_width']<len(v['primary_path']) for v in data),
                observed_held=sum(len(v['primary_path']) for v in data),all_verified_windows=len(table[0]),
                engine_accepted=sum(x['accepted'] for x in counts),engine_drafted=sum(x['drafted'] for x in counts),
                accepted_upper=sum(x[0] for x in bounds),committed_upper=sum(x[1] for x in bounds),
                exhaustive_target_rows=sum(len(f['alternate'])-f['j'] for v in data for f in v['forks']),
                misses=sum(v['primary']<min(len(v['primary_path']),len(v['gold'])) for v in data))
    write_json(out/'branches.json',data)
    write_json(out/'result.json',result)
    print(name,result,flush=True)
