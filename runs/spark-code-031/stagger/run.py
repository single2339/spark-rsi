from pathlib import Path
from statistics import mean
import json,sys
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
def records(p):return [json.loads(l) for l in p.read_text().splitlines() if l.startswith('{')]
arms=[2,3,2,3,3,2,3,2,2,3]*2
ref=Path('runs/spark-code-029/trace');p=read(ref/'train-protocol.json')
reqs=p['requests'];src={x['name']:x for x in records(ref/'train/head.log') if 'reply' in x}
rows=[{**q,'name':f'g{g}-q{j}','expect_sha':src[q['name']]['token_sha']} for g in range(20) for j,q in enumerate(reqs)]
binary=read(r/'trace-build.json')['sha256'];out=r/'train'
write_json(r/'protocol.json',dict(arms=arms,first_subgroup=[3]*10+[2]*10,requests=rows,profile=p['profile'],binary=binary,scope='Second subgroup admitted after exactly one target wave of the first. Each ten-burst block excludes two warmups.'))
if not (out/'head.log').exists():replay(read('domains/spark/engine-config.json'),p['profile'],binary,rows,out)
head=records(out/'head.log');groups=[x for x in head if 'engine_ns' in x];answers=[x for x in head if 'reply' in x]
assert len(answers)==80 and len({x['name'] for x in answers})==80 and [x['slack'] for x in groups]==arms
for x in answers:
    y=src[reqs[int(x['name'].split('-q')[1])]['name']]
    assert x['reason']=='stop' and x['equal'] and x['reply']==y['reply'] and x['token_sha']==y['token_sha']
expected=[3]*10+[2]*20
for role in ['head','worker']:
    raw=(out/(role+'.log')).read_text().splitlines()
    got=[json.loads(l[l.index('{"group_prefill":'):])['group_prefill'] for l in raw if '{"group_prefill":' in l]
    assert got==expected,(role,got)
result={}
for start,label in [(0,'3+1'),(10,'2+2')]:
    timed=groups[start+2:start+10];gains=[]
    for j in (0,2,4,6):
        t={x['slack']:x['engine_ns'] for x in timed[j:j+2]};gains.append(t[2]/t[3]-1)
    result[label]=dict(paired_mean=mean(gains),gains=gains,arms={str(k):dict(ms=mean(x['engine_ns'] for x in timed if x['slack']==k)/1e6,rounds=[x['rounds'] for x in timed if x['slack']==k]) for k in (2,3)})
write_json(r/'result.json',dict(answers=80,groups=groups,results=result));print(result)
