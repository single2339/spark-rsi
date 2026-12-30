from pathlib import Path
import json,statistics
from spark_rsi.engine_code import training_burst_times
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def stats(p):
    arms=[[read(p/f'{i}-{arm}.json') for i in range(4)] for arm in ('baseline','candidate')]
    rps=[sum(len(x['rows']) for x in group)/sum(x['metrics']['elapsed_s'] for x in group) for group in arms]
    for a,b in zip(*arms):
        for x in (a,b):
            assert x['metrics']['quality_pass_rate']==x['metrics']['slo_pass_rate']==1 and not x['faults']
        def signature(x):
            return {q['id']:(q['engine']['token_sha'],q['text'],q['finish_reason'],q['usage']) for q in x['rows']}
        assert signature(a)==signature(b)
    return dict(rps=rps,total_ratio=rps[1]/rps[0],paired=read(p/'decision.json')['relative_gains'])
decision=read(r/'api/decision.json')
assert decision['status']=='restored' and decision['recommended']=='parent' and not decision['validation']['accept']
reports={s:stats(r/'api'/s) for s in ('train','validation')}
reports['deployed']=stats(r/'original-audit')
previous=Path('runs/spark-code-011/original-train')
assert read(previous/'protocol.json')['tasks']==read(r/'workloads.json')['train']
def budget(p):
    samples=[read(f) for f in p.glob('*-baseline.json')]
    return statistics.mean(x['metrics']['elapsed_s'] for x in samples)*200
budgets=dict(train=budget(previous),test=budget(r/'original-audit'))
write_json(r/'result.json',dict(recommended='023',deployed='original',reports=reports,burst_target_ms=budgets,training_prefill=training_burst_times(r/'api')))
print(reports,budgets)
