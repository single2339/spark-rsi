import json, statistics,subprocess,sys
from pathlib import Path
from spark_rsi.engine_code import pair_lock, phase_profile
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p): return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
def run(name,tasks,ref):
 out=r/name
 try:
    with pair_lock():phase_profile(cfg,tasks,read('runs/spark-code-012/profile.json'),out,read(r/'trace-build.json')['sha256'],expert_markers=False)
 finally:
    if (out/'engine-transaction.json').exists():subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-019/'+name],check=True)
 data=read(out/'profile.json')
 def replies(d):return {x['name']:x['reply'] for x in d['head'] if 'reply' in x}
 assert len(replies(data))==4 and replies(data)==replies(read(ref))
 nodes={}
 for role in ['head','worker']:
    raw=[x for x in data[role] if 'gate_short_rows' in x]
    assert len(raw)==480 and {x['layer'] for x in raw}==set(range(40))
    arms={}
    for arm in [0,16,1,2,3,4]:
        by=[]; passes=[];words=0; errors=0;bad=0
        for li in range(40):
            v=[x for x in raw if x['gate_short_rows']==arm and x['layer']==li]
            assert len(v)==2 and v[0]['rep']+v[1]['rep']==11
            assert all(x['words']==2*7*1152*x['rows'] and x['ms']>0 for x in v)
            passes.append([x['ms'] for x in v]);by.append(statistics.mean(passes[-1]))
            words+=sum(x['words'] for x in v);errors+=sum(x['different'] for x in v);bad+=sum(x['nonfinite'] for x in v)
        arms[arm]=dict(ms=sum(by),passes=[sum(x[i] for x in passes) for i in range(2)],different=errors,nonfinite=bad,words=words,per_layer_ms=by)
    nodes[role]=arms
 eligible=[i for i in (2,3,4) if all(a[i]['different']==a[i]['nonfinite']==0 and a[16]['different']==a[0]['different']==0 and a[16]['nonfinite']==a[0]['nonfinite']==0 for a in nodes.values())]
 assert eligible
 # Rank by the slowest rank's time relative to the prior 16-row kernel.
 chosen=min(eligible,key=lambda i:max(a[i]['ms']/a[16]['ms'] for a in nodes.values())) if name=='measure' else read(r/'measure/summary.json')['selected']
 assert chosen in eligible
 result=dict(nodes=nodes,selected=chosen,exact_arms=eligible,answers=4,labels={0:'TensorFold 64',16:'fixed16',1:'mixed128',2:'mixed128 capped',3:'mixed64',4:'fixed16 layer-sized shared memory'})
 write_json(out/'summary.json',result)
 print(name,chosen,{role:{k:round(v['ms'],2) for k,v in arms.items()} for role,arms in nodes.items()},flush=True)
if __name__=='__main__':
 run('measure', read('runs/spark-code-012/workloads.json')['train'],'runs/spark-code-013/measure/profile.json')
 run('transfer',read('runs/spark-code-013/transfer-prompts.json'),'runs/spark-code-013/transfer-baseline/profile.json')
