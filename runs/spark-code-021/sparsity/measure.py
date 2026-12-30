from pathlib import Path
import sys,subprocess
from collections import Counter
from spark_rsi.engine_code import phase_profile,pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
sys.path.insert(0,str(r.parent))
from evaluate import read
cfg=read('domains/spark/engine-config.json')
profile=read('runs/spark-code-012/profile.json')
binary=read(r/'trace-build.json')['sha256']
for name,tasks in [('train',read('runs/spark-code-020/workloads.json')['train']),('research',read(r.parent/'research.json'))]:
    out=r/name
    if not (out/'profile.json').exists():
        try:
            with pair_lock():phase_profile(cfg,tasks,profile,out,binary,expert_markers=False)
        finally:
            if (out/'engine-transaction.json').exists():
                subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-021/sparsity/'+name],check=True)
    data=read(out/'profile.json')
    def answers(p):return {x['name']:x['reply'] for x in p['head'] if 'reply' in x and x['reason']=='stop'}
    gold=answers(read(r.parent/name/'profile.json'))
    assert len(gold)==4 and answers(data)==gold
    report={}
    for role in ('head','worker'):
        samples=[x for x in data[role] if 'zero_projection' in x]
        assert len(samples)==120 and [s['zero_projection'] for s in samples]==[0,1,2]*40
        fields=('members','zero_rows','zero_tiles','expert_zero_tiles','zero_experts','nonfinite','experts')
        totals=[]
        for k,width in enumerate([5120,5120,1152]):
            rows=samples[k::3];assert all(s['width']==width and s['members']>0 for s in rows)
            agg={f:sum(s[f] for s in rows) for f in fields}
            agg['member_tiles']=agg['members']*(width//16);agg['unique_expert_tiles']=agg['experts']*(width//16)
            assert agg['nonfinite']==0
            totals.append(agg)
        report[role]=totals
    write_json(out/'result.json',dict(ranks=report,exact_tokens=sum(map(len,gold.values())),restore=read(out/'final-health.json')['health']['status']))
    print(name,report,flush=True)
