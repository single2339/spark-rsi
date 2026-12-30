"""Directly measure 035 per-cohort expert membership at each prefill layer."""
import json
import sys
from pathlib import Path
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay

r=Path(__file__).parent
def read(p): return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
binary=read(r/'trace-build.json')['sha256']
summaries={}
for split,source in [('train',read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]),('transfer',read('runs/spark-code-034/independent-input.json'))]:
    jobs=[{k:v[k] for k in ('name','prompt','max_tokens')} for v in source]
    out=r/split
    write_json(r/(split+'-protocol.json'),dict(jobs=jobs,binary=binary,profile=profile))
    if not (out/'final-health.json').exists():
        replay(cfg,profile,binary,jobs,out)
    streams={}
    for rank in ('head','worker'):
        rows=[json.loads(x) for x in (out/(rank+'.log')).read_text().splitlines() if x.startswith('{')]
        if rank=='head':
            gold={q['name']:q['oracle'] for q in source}
            answers=[v for v in rows if 'reply' in v]
            assert len(answers)==4 and all(v['reason']=='stop' and v['reply']==gold[v['name']] for v in answers)
        streams[rank]=[v for v in rows if 'cohort_routes' in v]
    assert streams['head']==streams['worker'] and [v['cohort_routes'] for v in streams['head']]==list(range(40))
    trace=streams['head']
    write_json(out/'routes.json',trace)
    totals={}
    for cut in (1,2,3):
        a=(1<<cut)-1; b=15^a
        common=first=last=0
        for v in trace:
            for mask,n in enumerate(v['mask_bytes']):
                if mask&a and mask&b: common+=n
                elif mask&a: first+=n
                elif mask&b: last+=n
                else: assert n==0
        totals[cut]=dict(first_only_bytes=first, second_only_bytes=last,shared_bytes=common,
                         joint_bytes=first+last+common,split_bytes=first+last+2*common)
    assert len({x['joint_bytes'] for x in totals.values()})==1
    summaries[split]=dict(complete_answers=4,layer_count=40,ranks_agree=True,cuts=totals)
write_json(r/'result.json',dict(cases=summaries,interpretation='Real routing and per-expert compressed weight widths. Count each active expert once per group and layer. This does not measure physical traffic or prove that second-cohort routes can be known early.'))
