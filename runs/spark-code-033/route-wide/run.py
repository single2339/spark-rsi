"""Capture all actual target verifier routes at 48 rows. Exclude instrumentation from performance."""
import json,runpy,sys
from pathlib import Path
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def records(p):return [json.loads(l) for l in p.read_text().splitlines() if l.startswith('{')]
a=runpy.run_path('runs/spark-code-032/traffic-floor.py')
p=read('runs/spark-code-032/wide/train-protocol.json')
jobs=[q for q in p['requests'] if q['name'].startswith('g1-')]
assert len(jobs)==4 and all(q['oracle_cap']==48 for q in jobs)
binary=read(r/'trace-build.json')['sha256']
write_json(r/'protocol.json',dict(requests=jobs,profile=p['profile'],binary=binary,scope='Counter-only replay of the training 48-row oracle. Capture all 40 layers on both ranks. No timing in this result.'))
out=r/'train'
if not (out/'head.log').exists():replay(read('domains/spark/engine-config.json'),p['profile'],binary,jobs,out)
logs={k:records(out/(k+'.log')) for k in ('head','worker')}
for k,rs in logs.items():
    replies=[x for x in rs if 'reply' in x]
    if k=='head':assert len(replies)==4 and all(x['reply']==jobs[int(x['name'].split('-q')[1])]['oracle'] and x['equal'] and x['reason']=='stop' for x in replies)
parser=runpy.run_path('runs/spark-code-030/expert-budget.py')['parse']
sizes,waves=parser(logs['head'])
assert (sizes,waves)==parser(logs['worker']) and sizes==a['sizes'] and [len(vec) for vec,_ in waves]==[48,48,48,8]
pred=a['paths'];cache=a['cache'];dense=sum(a['dense'].values());measured=[];offsets=[]
changed=0;diff_layers=0;all_rows=0;seen=set()
seq=[q['prompt']+q['oracle'] for q in jobs]
for vector,layers in waves:
    assert set(layers)==set(range(40)) and all(len(rows)==len(vector) for rows in layers.values())
    nbytes=sum(sum(sizes[li][ex] for ex in set(e for p in picks for e in p)) for li,picks in layers.items())
    measured.append(nbytes)
    for row,(slot,pos,token) in enumerate(vector):
        assert pos in pred[slot] and seq[slot][pos]==token and (slot,pos) not in seen
        seen.add((slot,pos));all_rows+=1
        actual=frozenset((li,e) for li,ps in layers.items() for e in ps[row])
        diff=actual^pred[slot][pos]
        changed+=bool(diff);diff_layers+=len({li for li,e in diff})
        if diff:offsets.append((slot,pos,len(diff)))
assert all_rows==152
# Prediction of EOS terminates the request without ever feeding EOS as a target input.
assert all(set(pos for s,pos in seen if s==slot)==set(range(len(j['prompt']),len(j['prompt'])+len(j['oracle'])-1)) for slot,j in enumerate(jobs))
total=a['prefill']+sum(measured)+(len(measured)+1)*(dense-cache)
write_json(out/'result.json',dict(answers=4,head_worker_routes_equal=True,target_rows=all_rows,row_layers=all_rows*40,
    rows_with_any_route_difference_from_archive=changed,changed_row_layers=diff_layers,differences=offsets,
    decode_expert_bytes_per_rank_per_wave=measured,dense_bytes_per_call=dense,prefill_expert_bytes_per_rank=a['prefill'],
    floor_for_observed_schedule_ms=total/273e6,budget_ms=a['goal'],note='Exact route set differences compare actual 48-row forward to the archived path, not just final token parity. Logical compulsory footprint for the observed schedule, not hardware DRAM traffic.'))
print(all_rows,changed,diff_layers,measured,total/273e6)
