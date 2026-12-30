import json, time
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock,ssh
from spark_rsi.engine import EngineController
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json');cfg['timeout_s']=120
base=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
train=[s['prompt'] for s in read('runs/deploy-035/single-chinese.json')['samples']]
test=['用约两百个汉字向数据分析师说明怎样区分抽样偏差和随机误差，并各举一个例子。','请用约两百个汉字给组内新人说明日志、指标、链路追踪各自解决什么问题。','用约两百个汉字讨论为何评价中文问答模型时需要同时看事实准确性和引用质量。']
profiles={'035':base,'graph':{**base,'graphs':1},'graph4':{**base,'graphs':1,'fix_k':4},'fixed4':{**base,'fix_k':4},'fixed2':{**base,'fix_k':2}}
write_json(r/'protocol.json',dict(train=train,test=test,profiles=profiles,order=list(profiles),metric='sum(output tokens minus one) / sum(time between first and last visible content); exact token hashes and natural stop; test best qualified training challenger against 035; concurrency one'))
def measure(arm,prompts,split,reps,ref=None):
    data=[];ok=True
    for rep in range(reps):
        for j,p in enumerate(prompts):
            q=dict(id=str(j),prompt=p,max_tokens=768,expected='',check='exact')
            x=bench.request_task(cfg,q,time.monotonic())
            assert x.get('finish_reason')=='stop' and x['engine']['token_sha'] and x['usage']['completion_tokens']>30 and x['tpot_s']>0,x
            x.pop('ok');x['repetition']=rep
            if ref is not None:
                y=ref[j];ok &= all(x[k]==y[k] for k in ['text','usage','finish_reason']) and x['engine']['token_sha']==y['engine']['token_sha']
            data.append(x)
    n=sum(x['usage']['completion_tokens'] for x in data)
    draft=[x['speculative'] for x in data]
    out=dict(rows=data,match=ok,tps=(n-len(data))/sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in data),e2e_tps=n/sum(x['e2e_s'] for x in data),tokens=n,rounds=sum(x['rounds'] for x in draft),accepted=sum(x['accepted'] for x in draft),drafted=sum(x['drafted'] for x in draft))
    write_json(r/f'{split}-{arm}.json',out)
    print(split,arm,{k:v for k,v in out.items() if k!='rows'},flush=True)
    return out
images=read('runs/deploy-035/images.json')
try:
    with pair_lock(),EngineController(cfg,r) as ctrl:
        assert ctrl.baseline==base
        for h,role in ctrl.nodes:assert ssh(h,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==images[role]['binary']
        bench.request_task(cfg,dict(id='warm',prompt='直接回答二加二等于几。',expected='4',check='exact',max_tokens=24),time.monotonic())
        ref=measure('035',train,'train',2)
        held=measure('035',test,'test',2)
        candidates={}
        for label in ('graph','graph4','fixed4','fixed2'):
            ctrl.apply(profiles[label])
            measure(label,train[:1],'warm',1)
            candidates[label]=measure(label,train,'train',2,ref['rows'])
        best=max((k for k in candidates if candidates[k]['match']),key=lambda k:candidates[k]['tps'],default=None)
        result=None
        if best:
            ctrl.apply(profiles[best])
            measure(best,train[:1],'warmtest',1)
            result=measure(best,test,'test',2,held['rows'])
        write_json(r/'decision.json',dict(best_training_challenger=best,qualified=bool(result and result['match'] and result['tps']>held['tps'] and candidates[best]['tps']>ref['tps']),reached120=bool(result and result['match'] and result['tps']>=120 and candidates[best]['tps']>=120)))
finally:
    h=bench.health(cfg);assert h['status']=='ok' and not h['warming']
    state={}
    for role,im in images.items():
        actual=ssh(im['host'],'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]
        assert actual==im['binary']
        state[role]=actual
    write_json(r/'health-after.json',dict(health=h,binaries=state))
