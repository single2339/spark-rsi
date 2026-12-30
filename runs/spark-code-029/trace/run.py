from pathlib import Path
import sys,json
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
for split in ('train','transfer'):
    ref=Path('runs/spark-code-028')/split
    p=read(ref/'protocol.json')
    binary=read(r/'trace-build.json')['sha256']
    write_json(r/(split+'-protocol.json'),dict(profile=p['profile'],requests=p['requests'],binary=binary))
    out=r/split
    if not (out/'head.log').exists():replay(read('domains/spark/engine-config.json'),p['profile'],binary,p['requests'],out)
    def rows(role):
        return [json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
    replies=lambda rows:{x['name']:(x['reason'],x['reply'],x['token_sha']) for x in rows if 'reply' in x}
    head=rows('head');worker=rows('worker')
    actual=replies(head)
    assert len(actual)==4 and actual==replies(read(ref/'profile.json')['head']) and all(x[0]=='stop' for x in actual.values())
    inp=lambda records:[x for x in records if 'input_slot' in x]
    assert inp(head)==inp(worker) and len(inp(head))==len([x for x in head if 'pick_slot' in x])
    write_json(out/'checked.json',dict(answers=4,ranks_match=True,rows=len(inp(head))))
    print(split,len(inp(head)),flush=True)
