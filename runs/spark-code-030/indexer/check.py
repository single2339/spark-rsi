from pathlib import Path
import json,sys
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
for split in ('train','transfer'):
    ref=Path('runs/spark-code-028')/split
    p=read(ref/'protocol.json'); binary=read(r/'trace-build.json')['sha256'];out=r/split
    write_json(r/(split+'-protocol.json'),dict(profile=p['profile'],requests=p['requests'],binary=binary))
    if not (out/'head.log').exists(): replay(cfg,p['profile'],binary,p['requests'],out)
    ranks={}; signals={}
    for rank in ('head','worker'):
        data=[json.loads(l) for l in (out/(rank+'.log')).read_text().splitlines() if l.startswith('{')]
        if rank=='head':
            replies=lambda a:{x['name']:(x['reason'],x['reply'],x['token_sha']) for x in a if 'reply' in x}
            assert len(replies(data))==4 and replies(data)==replies(read(ref/'profile.json')['head'])
        records=[x for x in data if 'index_probe' in x]
        assert records and all(not x['pool'] and 0<x['columns']<=512 for x in records)
        signals[rank]=[{k:v for k,v in x.items() if k not in ('native_ms','direct_ms')} for x in records]
        def summary(rs):
            return dict(calls=len(rs),positions=sum(x['rows']*x['columns'] for x in rs),mismatches=sum(x['wrong'] for x in rs),native_ms=sum(x['native_ms'] for x in rs),direct_ms=sum(x['direct_ms'] for x in rs))
        ranks[rank]=dict(all=summary(records),keyed=summary([x for x in records if x['keyed']]),other=summary([x for x in records if not x['keyed']]),candidate_source=summary([x for x in records if x['source']]))
    assert signals['head']==signals['worker']
    write_json(out/'result.json',dict(answers_checked=4,rank_indices_agree=True,ranks=ranks))
    print(split,ranks,flush=True)
