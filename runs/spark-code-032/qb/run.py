"""Pair both kernels at each layer on the captured native BF16 buffers."""
import json,sys
from pathlib import Path
from statistics import mean
from spark_rsi.evolve import write_json

sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay

r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(x) for x in p.read_text().splitlines() if x.startswith('{')]
digest=read(r/'trace-build.json')['sha256']
for split in ('train','transfer'):
    old=Path('runs/spark-code-029/trace')
    proto=read(old/(split+'-protocol.json'))
    truth={x['name']:x for x in records(old/split/'head.log') if 'reply' in x}
    jobs=[{**q,'expect_sha':truth[q['name']]['token_sha']} for q in proto['requests']]
    write_json(r/(split+'-protocol.json'),dict(requests=jobs,profile=proto['profile'],binary=digest,
        comparison='Layerwise native wq_b vs combining consecutive short requests up to 128 rows. Include packing and per-request output scatter. Rotate ABBA/BAAB by layer; compare all BF16 outputs before RoPE. Full native stream advances with its original output.'))
    out=r/split
    if not (out/'head.log').exists():replay(read('domains/spark/engine-config.json'),proto['profile'],digest,jobs,out)
    data={k:records(out/(k+'.log')) for k in ('head','worker')}
    replies=[x for x in data['head'] if 'reply'in x]
    assert len(replies)==4 and all(x['equal'] and x['reason']=='stop' and x['reply']==truth[x['name']]['reply'] for x in replies)
    result={}
    for rank,log in data.items():
        phases=[x for x in log if 'qb_layer' in x]
        assert len(phases)==160
        arms={}
        for a in (0,1):
            times=[]
            for layer in range(40):
                pair=[x for x in phases if (x['qb_layer'],x['arm'])==(layer,a)]
                assert len(pair)==2 and sum(x['rep'] for x in pair)==3 and all(x['ms']>0 and x['words']>0 for x in pair)
                times.append(mean(x['ms'] for x in pair))
            rows=[x for x in phases if x['arm']==a]
            arms[a]=dict(ms=sum(times),layer_ms=times,**{k:sum(x[k] for x in rows) for k in ('words','diff','invalid')})
        assert arms[0]['diff']==arms[0]['invalid']==0
        result[rank]=arms
    write_json(out/'result.json',dict(answers=4,ranks=result))
    print(split,[(rank,[(round(x['ms'],2),x['diff'],x['invalid']) for x in arms.values()]) for rank,arms in result.items()],flush=True)
