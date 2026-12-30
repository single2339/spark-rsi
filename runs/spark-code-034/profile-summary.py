"""Reconcile split-vs-joint phase measurements against simultaneous rank wall times."""
import json,statistics
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
out={}
for split in ('train','independent'):
 p=r/'expert'/split
 x=read(p/'result.json')
 assert x['negative_control_pass'] and x['clean_eos']==52 and x['clean_answers']==52,split
 ranks={}
 raw={}
 for rank in ('head','worker'):
    arm=x['ranks'][rank]['arms']
    ts={v['joint_timing']:v for l in (p/(rank+'.log')).read_text().splitlines() if l.startswith('{') and 'joint_timing' in (v:=json.loads(l))}
    raw[rank]=ts;arms={}
    for i in (0,1):
        key=str(i);profile=ts[12+i];at=arm[key]
        uncovered=profile['trunk_ns']/1e6-at['total_experts_ms']
        assert uncovered>0 and all(t>0 for t in at['phases_ms'].values())
        arms[key]=dict(diagnostic_profiled_expert_ms=at['total_experts_ms'],profiled_backbone_ms=profile['trunk_ns']/1e6,
                     profiled_backbone_other_ms=uncovered,exclusive_expert_phases_ms=at['phases_ms'])
    ranks[rank]=arms
 means={k:statistics.mean(max(raw[rank][idx]['full_ns'] for rank in raw) for idx in ix)/1e6 for k,ix in [('joint',[2,5,7,8]),('separate',[3,4,6,9])]}
 out[split]=dict(means=means,joint_over_split_speedup=means['separate']/means['joint'],ranks=ranks,padded_future_rows=x['future_padding'])
write_json(r/'expert-comparison.json',out)
