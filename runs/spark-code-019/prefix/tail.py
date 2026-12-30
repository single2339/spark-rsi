"""Measure the cost of verifying a known first segment during target prefill."""
import json
from pathlib import Path

from spark_rsi.evolve import write_json

root = Path(__file__).parent
def read(p):
    return json.loads(Path(p).read_text())

cfg = read('domains/spark/engine-config.json')
profile = dict(parallel=8, drafts=1, graphs=0)
binary = read(root/'trace-build.json')['sha256']
source = Path('runs/spark-code-008/route-identity/measure')
inputs = read(source/'protocol.json')['requests']
gold = {x['name']: x['reply'] for x in read(source/'profile.json')['head'] if 'reply' in x}
budget = read('runs/spark-code-018/prefix-budget.json')
cuts = budget['best_fit_512']['prefix_lengths']
assert [x['name'] for x in inputs] == budget['requests']
assert sum(len(q['prompt']) for q in inputs)==414 and sum(cuts)==98
assert all(q['prompt'].count(128822)==1 and q['prompt'][-1]==128822 and 128822 not in gold[q['name']] and n<len(gold[q['name']]) for q,n in zip(inputs,cuts))
from driver import replay
records=[]
for index,extend in enumerate([0,1,1,0]):
    out=root/f'corrected-{index}'
    requests=[]
    for warm in [True,False]:
        for q,n in zip(inputs,cuts):
            count=0 if warm else n*extend
            requests.append(dict(name=('warm-' if warm else '')+q['name'],prompt=q['prompt']+gold[q['name']][:count],max_tokens=1 if warm else q['max_tokens']))
    write_json(root/f'corrected-{index}-protocol.json',dict(binary=binary,profile=profile,cuts=cuts,extend=extend,requests=requests))
    ranks=replay(cfg,profile,binary,requests,out)
    replies={x['name']:x for x in ranks['head'] if 'reply' in x}
    assert len(replies)==8
    for q,n in zip(inputs,cuts):
        row=replies[q['name']]
        assert row['reason']=='stop' and row['reply']==gold[q['name']][n*extend:]
    markers=[x for x in ranks['head'] if 'perfect_draft_backbone_ns' in x]
    assert [x['rows'] for x in markers]==[414,414+98*extend]
    for role,log in ranks.items():
        seen=False
        predicted=[[] for q in inputs]
        for row in log:
            if 'perfect_draft_backbone_ns' in row:
                predicted=[[] for q in inputs];seen=True
            if 'perfect_draft_stream' in row:
                predicted[row['perfect_draft_stream']].append(row['token'])
        assert seen and predicted==[gold[q['name']][:1+n*extend] for q,n in zip(inputs,cuts)],role
    prof=next(x['profile'] for x in ranks['head'] if 'profile' in x)
    summary=next(x for x in ranks['head'] if 'shared_rounds' in x)
    # Native driver reports mean wall time spent in core.step(). Warmup has no decode steps.
    step_ms=summary['steps']*prof['step_ms']
    backbone_ms=markers[-1]['perfect_draft_backbone_ns']/1e6
    record=dict(index=index,extend=extend,prefill_backbone_ms=backbone_ms,steps=summary['steps'],step_time_ms=step_ms,backbone_plus_steps_ms=backbone_ms+step_ms,full_output_tokens=sum(len(v) for v in gold.values()),correct_prefill_positions=4+98*extend,correct_remaining_tokens=sum(len(replies[q['name']]['reply']) for q in inputs))
    write_json(out/'result.json',record)
    records.append(record)
    print(record,flush=True)
write_json(root/'tail-results.json',records)
