from pathlib import Path
import sys,json
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
for split in ('train','transfer'):
    p=read(r.parent/'trace'/(split+'-protocol.json'));req=p['requests']
    truth=read('runs/spark-code-028/'+split+'/profile.json')
    answers={x['name']:x['reply'] for x in truth['head'] if 'reply' in x}
    tasks=[dict(q,name=f'g{g}-s{i}') for g in range(4) for i,q in enumerate(req)]
    out=r/split;binary=read(r/'trace-build.json')['sha256']
    write_json(r/(split+'-protocol.json'),dict(arms=['023','029']*2,profile=p['profile'],requests=tasks,binary=binary,metric='per-layer distinct routed and shared packed expert projection weights based on actual selected IDs and checkpoint widths; not hardware counter traffic.'))
    if not (out/'head.log').exists():replay(cfg,p['profile'],binary,tasks,out)
    ranks={}
    for role in ('head','worker'):
        entries=[json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
        groups=[]
        for x in entries:
            if 'group_prefill' in x:assert x['group_prefill']==4;groups.append([])
            if 'decode_route' in x:groups[-1].append(x)
        assert len(groups)==4
        metrics=[]
        for group in groups:
            assert group and len(group)%40==0
            assert [x['decode_route'] for x in group]==list(range(40))*(len(group)//40)
            metrics.append(dict(rounds=len(group)//40,rows=sum(x['rows'] for x in group if x['decode_route']==0),selected_packed_bytes=sum(x['gate_up']+x['down'] for x in group)))
        assert metrics[0]==metrics[2] and metrics[1]==metrics[3]
        ranks[role]=metrics[:2]
        if role=='head':
            replies=[x for x in entries if 'reply' in x]
            assert len(replies)==16
            for x in replies:
                i=int(x['name'].split('-s')[1]);assert x['reply']==answers[req[i]['name']] and x['reason']=='stop'
    assert ranks['head']==ranks['worker']
    pair=ranks['head'];n=sum(map(len,answers.values()))
    assert [x['rows'] for x in pair]==[read(r.parent/'row-comparison.json')[split][a]['rows'] for a in ('parent','candidate')]
    result=dict(parent=pair[0],candidate=pair[1],bytes_saved_per_rank=pair[0]['selected_packed_bytes']-pair[1]['selected_packed_bytes'],output_tokens_per_burst=n,answers_checked=16)
    write_json(out/'result.json',result);print(split,result,flush=True)
