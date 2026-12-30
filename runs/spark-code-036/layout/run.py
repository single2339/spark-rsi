import json,statistics,sys
from pathlib import Path
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
cfg=read('domains/spark/engine-config.json')
digest=read(r/'trace-build.json')['sha256']
for name,sources in [('train',read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]),('transfer',read('runs/spark-code-034/independent-input.json'))]:
    jobs=[dict(name=q['name'],prompt=q['prompt'],max_tokens=q['max_tokens']) for q in sources]
    write_json(r/(name+'-protocol.json'),dict(profile=profile,jobs=jobs,binary=digest,order='(012210 + layer) modulo 3, compare every FP32 output to shipped reference',parent='035',arms=['installed','rebuilt_stock','blocked64']))
    out=r/name
    if not (out/'head.log').exists():
        replay(cfg,profile,digest,jobs,out)
    ranks={}
    for role in ('head','worker'):
        data=[json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
        if role=='head':
            replies=[x for x in data if 'reply' in x]
            assert len(replies)==4
            gold={q['name']:q['oracle'] for q in sources}
            assert all(x['reason']=='stop' and x['reply']==gold[x['name']] for x in replies)
        gate=[x for x in data if 'layout_arm' in x]
        assert len(gate)==240 and [x['layer'] for x in gate]==[j for j in range(40) for _ in range(6)]
        summary={}
        for i in range(3):
            values=[x for x in gate if x['layout_arm']==i]
            assert len(values)==80 and all(v['ms']>0 and v['words']==2*v['rows']*7*1152 for v in values)
            summary[i]=dict(ms=sum(x['ms'] for x in values)/2,words=sum(x['words'] for x in values),different=sum(x['different'] for x in values),invalid=sum(x['invalid'] for x in values))
        assert summary[0]['different']==summary[0]['invalid']==0
        ranks[role]=dict(arms=summary,all_layer_pack_ms=sum(x['pack_ms'] for x in gate if x['rep']==0),max_layer_bytes=max(x['packed_bytes'] for x in gate),sum_layer_bytes=sum(x['packed_bytes'] for x in gate if x['rep']==0))
    write_json(out/'result.json',dict(ranks=ranks,clean_eos=4,eligible=all(not a['arms'][2]['different'] and not a['arms'][2]['invalid'] and a['arms'][2]['ms']<min(a['arms'][0]['ms'],a['arms'][1]['ms']) for a in ranks.values())))
    print(name,ranks,flush=True)
