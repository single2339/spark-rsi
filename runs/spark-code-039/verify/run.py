import json
import sys
from pathlib import Path
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay

r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
digest=read(r/'trace-build.json')['sha256']
summary={}
for split,src in [('train',read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]),('transfer',read('runs/spark-code-034/independent-input.json'))]:
    jobs=[{k:q[k] for k in ('name','prompt','max_tokens')} for q in src]
    write_json(r/(split+'-protocol.json'),dict(jobs=jobs,profile=profile,binary=digest))
    out=r/split
    if not (out/'final-health.json').exists():replay(cfg,profile,digest,jobs,out)
    ref=read(r.parent.with_name('spark-code-038')/'routes'/split/'routes.json')
    for rank in ('head','worker'):
        events=[json.loads(line) for line in (out/(rank+'.log')).read_text().splitlines() if line.startswith('{')]
        checks=[x for x in events if 'verified_gather' in x]
        assert [x['verified_gather'] for x in checks]==list(range(40)) and [x['rows'] for x in checks]==[sum(v['rows']) for v in ref]
        assert all(x['words']==2*5120*x['rows'] for x in checks)
        if rank=='head':
            gold={q['name']:q['oracle'] for q in src}
            ans=[x for x in events if 'reply' in x];assert len(ans)==4 and all(x['reason']=='stop' and x['reply']==gold[x['name']] for x in ans)
    summary[split]=dict(layers=40,complete_answers=4,words_per_rank=sum(x['words'] for x in checks),bits='All FP32 bits compared on both ranks using the two live TP outputs. A differing word aborts the process.')
    write_json(out/'result.json',summary[split])
write_json(r/'result.json',summary)
