from pathlib import Path
import json,sys,statistics
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
order=[0,1,0,1,1,0,1,0,0,1]
for split in ('train','transfer'):
    p=read(r.parent/'trace'/(split+'-protocol.json'));qs=p['requests']
    truth={x['name']:x for x in read('runs/spark-code-028/'+split+'/profile.json')['head'] if 'reply' in x}
    samples={};tokens=sum(len(x['reply']) for x in truth.values())
    for rev in (False,True):
        mode='reverse' if rev else 'forward'
        arms=[v^rev for v in order];out=r/(split+'-'+mode)
        requests=[dict(q,name=f'{mode}-g{g}-s{i}') for g in range(10) for i,q in enumerate(qs)]
        binary=read(r/'trace-build.json')['sha256']
        write_json(r/(out.name+'-protocol.json'),dict(arms=arms,excluded_warmup=2,binary=binary,profile=p['profile'],requests=requests))
        if not (out/'head.log').exists():replay(cfg,p['profile'],binary,requests,out)
        ranks={}
        for role in ('head','worker'):
            data=[json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
            groups=[]
            for x in data:
                if 'group_prefill' in x:
                    assert x['group_prefill']==4
                    groups.append([])
                if 'decode_route' in x:groups[-1].append(x)
            assert len(groups)==10
            metrics=[]
            for group in groups:
                assert group and len(group)%40==0 and [x['decode_route'] for x in group]==list(range(40))*(len(group)//40)
                metrics.append(dict(rounds=len(group)//40,rows=sum(x['rows'] for x in group if x['decode_route']==0),selected_bytes=sum(x['down']+x['gate_up'] for x in group)))
            ranks[role]=metrics
            if role=='head':
                events=[x for x in data if 'traffic_group' in x]
                assert [x['candidate'] for x in events]==arms and [x['traffic_group'] for x in events]==list(range(1,11))
                replies=[x for x in data if 'reply' in x];assert len(replies)==40
                for x in replies:
                    i=int(x['name'].split('-s')[1]);expected=truth[qs[i]['name']]
                    assert x['reason']=='stop' and x['reply']==expected['reply'] and x['token_sha']==expected['token_sha']
        assert ranks['head']==ranks['worker']
        samples[mode]=ranks['head']
    pairs=[]
    for i in range(2,10):
        a,b=samples['forward'][i],samples['reverse'][i]
        if order[i]:a,b=b,a
        pairs.append(dict(parent=a,candidate=b,bytes_saved=a['selected_bytes']-b['selected_bytes']))
    avg={arm:{k:statistics.mean(x[arm][k] for x in pairs) for k in ('rounds','rows','selected_bytes')} for arm in ('parent','candidate')}
    write_json(r/(split+'-result.json'),dict(ranks_agree=True,answers_checked=80,tokens_per_burst=tokens,means=avg,paired=pairs,mean_saved_per_output_token=(avg['parent']['selected_bytes']-avg['candidate']['selected_bytes'])/tokens,metric='Logical compressed bytes of distinct expert weights selected per layer per verification round per rank.'))
    print(split,avg,flush=True)
