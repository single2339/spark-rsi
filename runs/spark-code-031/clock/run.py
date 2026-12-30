from pathlib import Path
from statistics import mean
import json,sys
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
def records(p):return [json.loads(l) for l in p.read_text().splitlines() if l.startswith('{')]
arms=[2,3,2,3,3,2,3,2,2,3]
for split in ('train','transfer'):
    ref=Path('runs/spark-code-029/trace');p=read(ref/(split+'-protocol.json'))
    reqs=p['requests'];src={x['name']:x for x in records(ref/split/'head.log') if 'reply' in x}
    assert len(reqs)==len(src)==4
    rows=[{**q,'name':f'g{g}-q{j}','expect_sha':src[q['name']]['token_sha']} for g in range(10) for j,q in enumerate(reqs)]
    binary=read(r/'trace-build.json')['sha256'];out=r/split
    write_json(r/(split+'-protocol.json'),dict(arms=arms,requests=rows,profile=p['profile'],binary=binary,warmups=2,scope='Per-batch fresh scheduler, all four prompts available before prefill, warm weights, phase instrumentation off, one steady process.'))
    if not (out/'head.log').exists():replay(read('domains/spark/engine-config.json'),p['profile'],binary,rows,out)
    head=records(out/'head.log');groups=[x for x in head if 'engine_ns' in x];answers=[x for x in head if 'reply' in x]
    assert len(answers)==40 and len({x['name'] for x in answers})==40 and [x['slack'] for x in groups]==arms
    for x in answers:
        y=src[reqs[int(x['name'].split('-q')[1])]['name']]
        assert x['reason']=='stop' and x['equal'] and x['reply']==y['reply'] and x['token_sha']==y['token_sha']
    result={}
    for arm in (2,3):
        g=[x for x in groups[2:] if x['slack']==arm]
        result[str(arm)]=dict(mean_ms=mean(x['engine_ns'] for x in g)/1e6,rounds=[x['rounds'] for x in g])
    gains=[]
    for j in range(2,10,2):
        t={x['slack']:x['engine_ns'] for x in groups[j:j+2]};gains.append(t[2]/t[3]-1)
    write_json(out/'result.json',dict(arms=result,groups=groups,paired_gains=gains,paired_mean=mean(gains),answers_checked=40))
    print(split,result,gains,flush=True)
