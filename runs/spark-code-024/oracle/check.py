"""Retrospective stress test for an ideal draft. No candidate or proposer sees this input."""
from pathlib import Path
import json, sys
from spark_rsi.evolve import write_json
r=Path(__file__).parent
ref=r.parent/'warm/test'
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
binary=read('runs/spark-code-019/prefix/trace-build.json')['sha256']
source=read(ref/'protocol.json')['requests']
gold={x['name']:x['reply'] for x in read(ref/'profile.json')['head'] if 'reply' in x and x['reason']=='stop'}
assert len(source)==len(gold)==4
requests=[]
modes=['warm','control','ideal','ideal','control']
for i,mode in enumerate(modes):
    for q in source:
        reply=gold[q['name']]
        assert q['prompt'][-1]==128822 and 128822 not in reply and reply[-1]==1
        suffix=reply[:-1] if mode=='ideal' else []
        requests.append(dict(name=f'{i}-'+q['name'],prompt=q['prompt']+suffix,max_tokens=1))
profile=dict(parallel=8,drafts=0,graphs=0)
write_json(r/'protocol.json',dict(binary=binary,profile=profile,modes=modes,requests=requests,oracle=True))
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
out=r/'measure'
if not (out/'head.log').exists():replay(cfg,profile,binary,requests,out)
results={}
for role in ('head','worker'):
    records=[json.loads(line) for line in (out/(role+'.log')).read_text().splitlines() if line.startswith('{')]
    bursts=[]
    for row in records:
        if 'perfect_draft_backbone_ns' in row:
            bursts.append(dict(rows=row['rows'],ms=row['perfect_draft_backbone_ns']/1e6,predicted=[[] for _ in source]))
        if 'perfect_draft_stream' in row:
            bursts[-1]['predicted'][row['perfect_draft_stream']].append(row['token'])
    assert len(bursts)==len(modes),(role,[x['rows'] for x in bursts])
    for i,(burst,mode) in enumerate(zip(bursts,modes)):
        assert burst['rows']==sum(len(q['prompt']) for q in requests[i*4:i*4+4])
        wanted=[gold[q['name']] if mode=='ideal' else gold[q['name']][:1] for q in source]
        burst['target_tokens']=[len(w) for w in wanted]
        burst['exact']=[pred==w for pred,w in zip(burst['predicted'],wanted,strict=True)]
        burst['mode']=mode
    results[role]=bursts
assert all(a['predicted']==b['predicted'] for a,b in zip(results['head'],results['worker'],strict=True))
target=read(r.parent/'result.json')['burst_target_ms']['test']
write_json(r/'result.json',dict(target_ms=target,ranks=results,warmup_excluded=True,model_answers_injected=True,deployable=False))
print([(b['mode'],round(b['ms'],2),sum(b['exact'])) for b in results['head']])
