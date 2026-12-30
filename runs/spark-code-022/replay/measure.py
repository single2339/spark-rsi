from pathlib import Path
from statistics import mean
import json,sys,subprocess
from spark_rsi.engine_code import phase_profile,pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
for name,tasks,ref in [('train',read(r.parent/'workloads.json')['train'],'runs/spark-code-008/route-identity/measure'),('research',read('runs/spark-code-021/research.json'),'runs/spark-code-021/research-base')]:
    out=r/name
    if not (out/'profile.json').exists():
        try:
            with pair_lock():phase_profile(cfg,tasks,read('runs/spark-code-012/profile.json'),out,read(r/'trace-build.json')['sha256'],expert_markers=False)
        finally:
            if (out/'engine-transaction.json').exists():subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-022/replay/'+name],check=True)
    d=read(out/'profile.json')
    def answers(p):return {x['name']:x['reply'] for x in p['head'] if 'reply' in x and x['reason']=='stop'}
    gold=answers(read(Path(ref)/'profile.json'))
    assert answers(d)==gold and len(gold)==4
    result={}
    for role in ('head','worker'):
        rows=[x for x in d[role] if 'gather_layer' in x]
        assert len(rows)==240 and all(x['streams']==4 and x['ms']>0 for x in rows)
        result[role]={}
        for arm in (0,1,2):
            layers=[[x for x in rows if x['gather_layer']==li and x['arm']==arm] for li in range(40)]
            assert all(len(pair)==2 and pair[0]['rep']+pair[1]['rep']==5 for pair in layers)
            result[role][arm]=dict(total_ms=sum(mean(x['ms'] for x in pair) for pair in layers),words=sum(pair[0]['words'] for pair in layers))
    write_json(out/'result.json',dict(ranks=result,exact_tokens=sum(map(len,gold.values()))))
    print(name,result,flush=True)
