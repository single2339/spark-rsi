"""Native training and independent replays with untouched output and rollback verification."""
import json,statistics,subprocess,sys
from pathlib import Path
from spark_rsi.engine_code import pair_lock,phase_profile
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
params=read('runs/spark-code-012/profile.json')
def run(name,tasks,binary):
    out=r/name
    try:
        with pair_lock():phase_profile(cfg,tasks,params,out,binary,expert_markers=False)
    finally:
        if (out/'engine-transaction.json').exists():
            subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-020/'+name],check=True)
    return read(out/'profile.json')

def summarize(name,data,reference):
    def replies(d):return {x['name']:x['reply'] for x in d['head'] if 'reply' in x and x['reason']=='stop'}
    assert len(replies(data))==4 and replies(data)==replies(reference)
    result={}
    for role in ['head','worker']:
        rows=[x for x in data[role] if 'query_layer' in x]
        assert len(rows)==320
        arms={}
        for arm in range(4):
            groups=[]
            for layer in range(40):
                pair=[x for x in rows if x['query_layer']==layer and x['arm']==arm]
                assert len(pair)==2 and pair[0]['rep']+pair[1]['rep']==7
                assert all(x['rows']>0 and x['words']>0 and x['ms']>0 for x in pair)
                groups.append(pair)
            arms[arm]={k:sum(statistics.mean(x[k] for x in pair) for pair in groups) for k in ['ms','pack_ms','projection_ms','rest_ms']}
            arms[arm].update({k:sum(x[k] for pair in groups for x in pair) for k in ['qdiff','kdiff','invalid','words']})
        assert arms[0]['qdiff']==arms[0]['kdiff']==arms[0]['invalid']==0
        result[role]=arms
    exact=[i for i in [1,2,3] if all(a[i]['qdiff']==a[i]['kdiff']==a[i]['invalid']==0 for a in result.values())]
    winner=(min(exact,key=lambda i:max(a[i]['ms']/a[0]['ms'] for a in result.values())) if exact else None) if name=='train' else read(r/'train/summary.json')['selected']
    gains={role:arm[0]['ms']/arm[winner]['ms']-1 for role,arm in result.items()} if winner is not None else {}
    write_json(r/name/'summary.json',dict(ranks=result,exact=exact,selected=winner,gains=gains,replies=replies(data)))
    print(name,winner,gains,{k:{i:(round(v['ms'],2),v['qdiff'],v['kdiff']) for i,v in a.items()} for k,a in result.items()},flush=True)

if __name__=='__main__':
    tasks=read(r/'workloads.json')
    binary=read(r/'trace-build.json')['sha256']
    summarize('train',run('train',tasks['train'],binary),read('runs/spark-code-019/measure/profile.json'))
    base=run('independent-baseline',tasks['test'],read('runs/spark-code-009/trace-build.json')['sha256'])
    summarize('independent',run('independent',tasks['test'],binary),base)
