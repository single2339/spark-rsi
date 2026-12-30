from pathlib import Path
from statistics import mean
import json,sys
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
def records(p):return [json.loads(l) for l in p.read_text().splitlines() if l.startswith('{')]
arms=read(r/'order.json');assert len(arms)==22
for split in ('train','transfer'):
    ref=Path('runs/spark-code-029/trace');p=read(ref/(split+'-protocol.json'))
    truth={x['name']:x for x in records(ref/split/'head.log') if 'reply' in x};assert len(truth)==4
    rows=[{**q,'name':f'g{g}-q{j}','expect_sha':truth[q['name']]['token_sha']} for g in range(len(arms)) for j,q in enumerate(p['requests'])]
    binary=read(r/'trace-build.json')['sha256'];out=r/split
    write_json(r/(split+'-protocol.json'),dict(arms=arms,requests=rows,profile=p['profile'],binary=binary,warmups=3,final_flush=1))
    if not (out/'head.log').exists():replay(read('domains/spark/engine-config.json'),p['profile'],binary,rows,out)
    counts={};coverage={}
    for role in ('head','worker'):
        rec=records(out/(role+'.log'))
        if role=='head':head=rec
        c=[x for x in rec if 'pref_group' in x]
        assert [x['arm'] for x in c]==arms[:-1] and [x['pref_group'] for x in c]==list(range(1,22))
        for x in c:
            assert x['other']>0 and x['next']>0
            assert x['sent_other']==x['other'] and x['sent_next']==x['next']
        counts[role]=c
        f=[x for x in rec if 'ff_group' in x]
        assert [x['ff_group'] for x in f]==list(range(1,22))
        coverage[role]=f
    groups=[x for x in head if 'engine_ns' in x];answers=[x for x in head if 'reply' in x]
    assert len(answers)==len(rows) and len({x['name'] for x in answers})==len(rows)
    assert [x['group'] for x in groups]==list(range(1,23))
    for x in answers:
        t=truth[p['requests'][int(x['name'].split('-q')[1])]['name']]
        assert x['reason']=='stop' and x['equal'] and x['reply']==t['reply'] and x['token_sha']==t['token_sha']
    summary={}
    for arm in (0,1,2):
        indices=[i for i in range(3,21) if arms[i]==arm]
        gains=[]
        for i in range(3,21,3):
            times={arms[j]:groups[j]['engine_ns'] for j in range(i,i+3)}
            gains.append(times[0]/times[arm]-1)
        summary[str(arm)]=dict(mean_ff_bytes={role:{k:mean(coverage[role][i][k] for i in indices) for k in ('gate','up','down','router','hc')} for role in coverage},mean_batch_ms=mean(groups[i]['engine_ns'] for i in indices)/1e6,mean_steps_ms=mean(groups[i]['steps_ns'] for i in indices)/1e6,
                               rounds=[groups[i]['rounds'] for i in indices],paired_gains=gains,mean_gain=mean(gains),
                               mean_logical_prefetch_GB={role:mean(counts[role][i]['sent_other']+counts[role][i]['sent_next'] for i in indices)/1e9 for role in counts})
    for role in coverage:
        native,priority,capacity=[summary[k]['mean_ff_bytes'][role] for k in ('0','1','2')]
        assert priority['gate']+priority['up']>native['gate']+native['up'] and sum(capacity.values())>sum(native.values())
    write_json(out/'result.json',dict(answers=len(rows),summary=summary,groups=groups,dispatch=counts,covered=coverage))
    if split=='train':
        selected=max(summary,key=lambda a:summary[a]['mean_gain'])
        write_json(r/'selection.json',dict(selected=int(selected),basis='six complete training triplets, mean within-triplet goodput gain',training=summary))
    print(split,[(a,round(s['mean_batch_ms'],2),round(s['mean_gain']*100,2),s['mean_logical_prefetch_GB']) for a,s in summary.items()],flush=True)
