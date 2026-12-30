"""Measure phase costs on the same target rows with all future tokens provided for free."""
import base64
import json
import statistics
import struct
import sys
from pathlib import Path

from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay

root = Path(__file__).parent
previous = root.parent.with_name('spark-code-034')
read = lambda p: json.loads(Path(p).read_text())
phases = ['engram_and_tap','attention_mix','attention','attention_gather','ffn_mix','route','expert','expert_gather','between']
binary = read(root/'trace-build.json')['sha256']
for split in ('train','independent'):
    protocol = read(previous/'joint'/(split+'-protocol.json'))
    source = (read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4] if split=='train'
              else read(previous/'independent-input.json'))
    jobs=protocol['requests'][:16]+[{**q,'name':f'g4-q{j}'} for j,q in enumerate(protocol['requests'][-4:])]
    out=root/split
    write_json(root/(split+'-protocol.json'),dict(requests=jobs,binary=binary,profile=protocol['profile'],phases=phases,
               scope='g0 warmup; g1 control; g2,g3 per-phase CUDA events on both ranks; g4 deliberately false continuation'))
    if not (out/'head.log').exists():
        replay(read('domains/spark/engine-config.json'),protocol['profile'],binary,jobs,out)
    ranks={}
    for rank in ('head','worker'):
        rows=[json.loads(line) for line in (out/(rank+'.log')).read_text().splitlines() if line.startswith('{')]
        timings=[row for row in rows if 'joint_timing' in row]
        assert [row['joint_timing'] for row in timings]==list(range(5))
        predictions={(row['joint_group'],row['stream']):[z[0] for z in struct.iter_unpack('<I',base64.b64decode(row['tokens'],validate=True))]
                     for row in rows if 'joint_group' in row}
        assert len(predictions)==20
        for g in range(4):
            for q,ref in enumerate(source):
                assert predictions[g,q]==ref['oracle']
        j=protocol['corrupt_stream']; wanted=jobs[16+j]['prompt'][len(source[j]['prompt']):]
        bad=next(k for k,(got,prop) in enumerate(zip(predictions[4,j],wanted)) if got!=prop)
        assert bad==protocol['corrupt_offset'] and predictions[4,j][bad]==source[j]['oracle'][bad]
        if rank=='head':
            replies=[row for row in rows if 'reply' in row and not row['name'].startswith('g4-')]
            assert len(replies)==16 and all(row['reason']=='stop' and row['reply']==[1] for row in replies)
        groups=[]
        for g in (2,3):
            samples=[row for row in rows if row.get('phase_group')==g]
            assert [row['layer'] for row in samples]==list(range(40))
            vals={name:sum(row['ms'][k] for row in samples) for k,name in enumerate(phases)}
            residual=timings[g]['trunk_ns']/1e6-sum(vals.values())
            assert residual >= -0.1 and abs(residual)<35, (rank,g,residual)
            groups.append({**vals,'outside_layer_events':residual})
        ranks[rank]=dict(samples=groups,mean_ms={k:statistics.mean(g[k] for g in groups) for k in groups[0]},
                     full_target_ms=[t['full_ns']/1e6 for t in timings],
                     backbone_ms=[t['trunk_ns']/1e6 for t in timings])
    write_json(out/'result.json',dict(ranks=ranks,verified_clean_answers=16,negative_rejected_at=bad,
               scope='Warm oracle diagnostic only, not ordinary service. Event intervals can include stream idle and rank waits.'))
    print(split,ranks['head']['mean_ms'],flush=True)

names=['q_a_and_kv','q_b_and_norm','q_rope_and_window','kv_source_update','indexer_and_layout','sparse_attention','o_rope_and_ring','wo_a','wo_b']
for split in ('train','independent'):
    totals={}
    for rank in ('head','worker'):
        logs=[json.loads(l) for l in (root/split/(rank+'.log')).read_text().splitlines() if l.startswith('{')]
        samples=[]
        for group in (2,3):
            phases=[v for v in logs if v.get('detail_group')==group]
            assert [v['layer'] for v in phases]==list(range(40))
            measured={name:sum(v['ms'][k] for v in phases) for k,name in enumerate(names)}
            outer=sum(v['ms'][2] for v in logs if v.get('phase_group')==group)
            assert abs(outer-sum(measured.values()))<5
            samples.append(measured)
        totals[rank]={n:statistics.mean([x[n] for x in samples]) for n in names}
    write_json(root/split/'attention.json',totals)
