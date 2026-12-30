"""Measure the cost of verifying a known first segment during target prefill."""
import json
import statistics
from pathlib import Path

from spark_rsi.evolve import write_json

root = Path(__file__).parent
def read(p):
    return json.loads(Path(p).read_text())

cfg = read('domains/spark/engine-config.json')
profile = dict(parallel=8, drafts=0, graphs=0)
binary = read('runs/spark-code-016/trace-build.json')['sha256']
source = Path('runs/spark-code-008/route-identity/measure')
inputs = read(source/'protocol.json')['requests']
gold = {x['name']: x['reply'] for x in read(source/'profile.json')['head'] if 'reply' in x}
budget = read('runs/spark-code-018/prefix-budget.json')
cuts = budget['best_fit_512']['prefix_lengths']
assert [x['name'] for x in inputs] == budget['requests']
assert sum(len(q['prompt']) for q in inputs)==414 and sum(cuts)==98
assert all(q['prompt'].count(128822)==1 and q['prompt'][-1]==128822 and 128822 not in gold[q['name']] and n<len(gold[q['name']]) for q,n in zip(inputs,cuts))
# The third group is instrumented by 016. Exclude all three warmup groups.
order = [0,1,0, 0,1,1,0, 1,0,0,1]
rows = []
for group,extend in enumerate(order):
    for q,n in zip(inputs,cuts):
        rows.append(dict(name=f"{group}-{q['name']}",prompt=q['prompt']+gold[q['name']][:n*extend],max_tokens=1))
write_json(root/'protocol.json',dict(binary=binary,profile=profile,order=order,cuts=cuts,requests=rows))
from driver import replay
ranks=replay(cfg,profile,binary,rows,root/'replay')
obs={}
for role,entries in ranks.items():
    groups=[]
    for x in entries:
        if 'perfect_draft_backbone_ns' in x:
            groups.append(dict(ms=x['perfect_draft_backbone_ns']/1e6,rows=x['rows'],streams=x['streams'],tokens=[[] for _ in inputs]))
        if 'perfect_draft_stream' in x:
            group=groups[-1]
            tokens=group['tokens'][x['perfect_draft_stream']]
            assert len(tokens)==x['offset']
            tokens.append(x['token'])
    assert len(groups)==len(order)
    for extend,g in zip(order,groups):
        assert g['rows']==414+98*extend and g['streams']==4
        expected=[gold[q['name']][:1+n*extend] for q,n in zip(inputs,cuts)]
        assert all(len(x)==len(y) for x,y in zip(g['tokens'],expected))
        g['different']=sum(x!=y for got,want in zip(g['tokens'],expected) for x,y in zip(got,want))
        g['positions']=sum(map(len,expected))
    times=[[g['ms'] for extend,g in zip(order[3:],groups[3:]) if extend==a] for a in (0,1)]
    control,extended=map(statistics.median,times)
    obs[role]=dict(groups=groups,baseline_ms=control,extended_ms=extended,extra_ms=extended-control)
write_json(root/'results.json',obs)
print({role:[v['baseline_ms'],v['extended_ms'],v['extra_ms'],sum(g['different'] for g in v['groups'])] for role,v in obs.items()})
