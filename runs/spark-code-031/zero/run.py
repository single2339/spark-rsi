from collections import Counter
from pathlib import Path
import json,sys
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
for split in ['train','transfer']:
    ref=Path('runs/spark-code-029/trace')/split
    protocol=read(ref.parent/(split+'-protocol.json'))
    binary=read(r/'trace-build.json')['sha256'];out=r/split
    write_json(r/(split+'-protocol.json'),dict(binary=binary,requests=protocol['requests'],profile=protocol['profile'],parent='023',scope='Post-FWHT native packed weight inputs, signed zeros. Statistics only, no timing, no promotion.'))
    if not (out/'head.log').exists():replay(cfg,protocol['profile'],binary,protocol['requests'],out)
    ranks={};shapes=[]
    def records(path):
        return [json.loads(l) for l in path.read_text().splitlines() if l.startswith('{')]
    for role in ('head','worker'):
        rows=records(out/(role+'.log'))
        if role=='head':
            answers=lambda rs:{x['name']:(x['reason'],x['reply'],x['token_sha']) for x in rs if 'reply' in x}
            assert len(answers(rows))==4 and answers(rows)==answers(records(ref/'head.log'))
        probes=[x for x in rows if 'zero_layer'in x]
        assert len(probes)>0 and len(probes)%120==0
        assert [(x['zero_layer'],x['part']) for x in probes]==[(l,p) for l in range(40) for p in range(3)]*(len(probes)//120)
        shapes.append([(x['zero_layer'],x['part'],x['rows'],x['count']) for x in probes])
        groups=[Counter() for _ in range(3)]
        for x in probes:
            assert x['count']==x['rows']*7*[5120,5120,1152][x['part']] and x['nonfinite']==0
            groups[x['part']].update({k:x[k] for k in ('count','zeros','z16','z128','nonfinite')})
        ranks[role]=dict(waves=len(probes)//120,projections=dict(zip(('gate','up','down'),groups)))
    assert shapes[0]==shapes[1]
    write_json(out/'result.json',dict(answers_checked=4,ranks=ranks))
    print(split,ranks,flush=True)
