import base64,json,struct,sys
from pathlib import Path
from statistics import median
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
training=read('runs/spark-code-032/wide/train-protocol.json')
cases={'train':training['requests'][:4],'transfer034':read('runs/spark-code-034/independent-input.json'),'transfer039':read('runs/spark-code-040/independent-input.json')}
schedule=read(r/'schedule.json')
requests=[]
for i,t in enumerate(schedule):
    for j,q in enumerate(cases[t['case']]):
        seq=q['prompt']+(q['oracle'][:-1] if t['mode']=='teacher' else [])
        assert seq.count(128822)==1 and q['oracle'][-1]==1
        requests.append(dict(name=f'g{i}-q{j}',prompt=seq,max_tokens=1))
binary=read(r/'trace-build.json')['sha256']
out=r/'capture'
if not (out/'final-health.json').exists():
    replay(cfg,training['profile'],binary,requests,out)
def get(role):return [json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
head,worker=map(get,('head','worker'))
def extract(rows):
    d={}
    for x in rows:
        if 'joint_group' in x:
            key=x['joint_group'],x['stream'];assert key not in d
            d[key]=[v for v, in struct.iter_unpack('<I',base64.b64decode(x['tokens'],validate=True))]
    return d
pred=extract(head)
assert pred==extract(worker) and len(pred)==len(requests)
time=[]
for rows in (head,worker):
    time.append({x['joint_timing']:x for x in rows if 'joint_timing'in x})
assert len(time[0])==len(time[1])==len(schedule)
replies={x['name']:x for x in head if 'reply'in x}
assert len(replies)==len(requests)
groups={}
for i,t in enumerate(schedule):
    output=[pred[i,j] for j in range(4)]
    for j,q in enumerate(cases[t['case']]):
        gold=q['oracle'] if t['mode']=='teacher' else q['oracle'][:1]
        assert len(output[j])==len(gold)
        assert replies[f'g{i}-q{j}']['reply']==output[j][-1:]
        if t['arm']==0:assert output[j]==gold
    groups[t['case'],t['mode'],t['arm']]=dict(output=output,ms=max(x[i]['full_ns'] for x in time)/1e6,trunk_ms=max(x[i]['trunk_ns'] for x in time)/1e6)
summary={}
for name,qs in cases.items():
    summary[name]={}
    for arm in range(5):
        a,b,y=[groups[name,t,arm] for t in ('prompt-a','prompt-b','teacher')]
        assert a['output']==b['output']
        prefix=[];pos=0
        for j,q in enumerate(qs):
            g=q['oracle'];full=y['output'][j]
            hits=next((k for k,(v,w) in enumerate(zip(full,g,strict=True)) if v!=w),len(g))
            prefix.append(min(hits,len(g)-1) if a['output'][j][0]==g[0] else 0)
            pos+=sum(v==w for v,w in zip(full,g,strict=True))
        summary[name][str(arm)]=dict(first=sum(a['output'][j]==q['oracle'][:1] for j,q in enumerate(qs)),
                  teacher_hits=pos,teacher_positions=sum(len(q['oracle']) for q in qs),
                  prefix=prefix,total_prefix=sum(prefix),prompt_ms=[a['ms'],b['ms']],prompt_trunk_ms=[a['trunk_ms'],b['trunk_ms']],teacher_ms=y['ms'])
winner=max(range(1,4),key=lambda i:(summary['train'][str(i)]['total_prefix'],-median(summary['train'][str(i)]['prompt_ms'])))
write_json(r/'result.json',dict(scope='Provisional TensorFold drafter only. Gold-context predictions stop accumulating at first miss. Require prompt-only first prediction. Measure both warm prompt-only repetitions with the slower rank. Arm 4 is shared-only lower-work diagnostic; full arm control verifies each gold token.',arms=['full','top4_raw','top4_normalized','top2_normalized','shared_only'],training_selected=winner,cases=summary))
