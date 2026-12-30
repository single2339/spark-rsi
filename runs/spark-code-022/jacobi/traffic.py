"""Charge only verified correct input rows, granting a perfect cache of the committed prefix."""
from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
source=Path('runs/spark-code-018/prefix-budget.py')
env={'__file__':str(source)}
exec(compile(source.read_text().split('def cost(cut):')[0],str(source),'exec'),env)
res=read(r/'train/result.json')
if res['exact']!=4:raise SystemExit('No complete workload-equivalent run for the traffic bound')
steps,weight=env['steps'],env['weight']
req=read(r/'train/protocol.json')['requests']
assert all(q['name']==k['name'] and q['prompt']==k['prompt'] for q,k in zip(req,env['req'],strict=True))
trace=[x for x in read(r/'train/profile.json')['head'] if 'jacobi_slot' in x]
groups=[set() for _ in range(res['sweeps'])]
groups[0].update(env['preitems'])
seen=[[] for _ in steps]
for x in trace:
    s=x['jacobi_slot'];start=x['from'];end=start+x['gain']
    for pos in range(max(start-1,0),end-1):
        groups[x['pass']].update(steps[s][pos]);seen[s].append(pos)
assert all(ids==list(range(len(seq))) for ids,seq in zip(seen,steps))
logical=[sum(map(weight,g)) for g in groups]
physical=sum(max(0,n-128*2**20) for n in logical)
budget=read('runs/spark-code-021/cache-budget.json')['fivefold_ms']
data=dict(passes=len(groups),charged_true_decode_positions=sum(map(len,steps)),logical_bytes_by_pass=logical,
          ideal_per_rank_LPDDR_bytes=physical,minimum_ms_at_273gb_s=physical/273e6,fivefold_ms=budget,
          conditions='Existing complete selected compressed matrices, same accepted-prefix progression, free within-pass reuse, 128 MiB free at each pass boundary. No incorrect speculative positions, no prefix recomputation, all four streams may share a pass.')
write_json(r/'traffic.json',data);print(data)
