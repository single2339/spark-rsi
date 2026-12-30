"""Use real model GPU pointers to time read-only passes over complete oracle weight footprints."""
import json,statistics,sys
from pathlib import Path
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json'); profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
qs=read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]
out=r/'capture'
if not (out/'final-health.json').exists():
    replay(cfg,profile,read(r/'trace-build.json')['sha256'],[{k:q[k] for k in ('name','prompt','max_tokens')} for q in qs],out)
cases=['train','independent034','independent039']
footprints=[read('runs/spark-code-'+d+'/joint/'+s+'/result.json')['expert_bytes_per_rank'] for d,s in [('034','train'),('034','independent'),('040','independent')]]
rank_meta=read(r.parent/'rank-segments.json');dense=read('runs/spark-code-032/traffic-floor.json')['dense_bytes_total']
result={}
for ix,rank in enumerate(('head','worker')):
    records=[json.loads(x[x.index('{'):]) for x in (out/(rank+'.log')).read_text().splitlines() if x.startswith('{')]
    if rank=='head':
        ans=[x for x in records if 'reply' in x]
        assert len(ans)==4 and all(x['reason']=='stop' for x in ans) and {x['name']:x['reply'] for x in ans}=={q['name']:q['oracle'] for q in qs}
    rows=[x for x in records if 'rsi_scan' in x];assert len(rows)==30
    vocab,=[x[-1] for k,x in rank_meta[ix]['parts'].items() if k.startswith('head|') and k.endswith('|tr')]
    summary={}
    for i,case in enumerate(cases):
        summary[case]={}; footprint=footprints[i]
        for split,mode in enumerate(('joint','separate')):
            data=[x for x in rows if x['rsi_scan']==i and x['split']==split]
            assert [v['rep'] for v in data]==list(range(5))
            expert=footprint['prompt']+footprint['future'] if split else footprint['union']
            total=expert+(dense+vocab)*(1+split)
            assert all(v['experts']==expert and v['bytes']==total for v in data)
            summary[case][mode]=dict(expert_bytes=expert,partial_dense_and_vocab_bytes=total-expert,total_bytes=total,
                  median_ms=statistics.median(v['ms'] for v in data[1:]),run_ms=[v['ms'] for v in data[1:]],segments=data[0]['segments'])
    result[rank]=summary
write_json(r/'result.json',dict(ranks=result,answers_checked=4,scope='CUDA events cover one read and one warp checksum reduction per layer per pass on actual packed GPU weight pointers. Prefetch, mathematical projections, speculative draft, interconnect, runtime/HTTP excluded. The joint schedule is an oracle.'))
