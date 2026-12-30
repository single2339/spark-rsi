"""Freeze a scalar-gap test on training data. Count false acceptances on other inputs."""
import json
from collections import defaultdict
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(p.read_text())
sets=('train','history034','history042','wrong034')
mode=read(r/'schedule.json')
rows={k:read(r/k/'rows.json') for k in sets}
budgets=read(Path('runs/spark-code-040/prefix/frontier.json'))['cases']
out={}
for arm in (1,3,4):
    def take(split):
        return [v for v in rows[split] if mode[v['margin_group']]==arm]
    train=take('train')
    # Accept only gaps STRICTLY larger than every observed incorrect prediction in training.
    # In the absence of training errors, only ties are excluded.
    threshold=max([0.0]+[v['gap'] for v in train if v['reference']!=v['candidate']])
    result={}
    for name in sets:
        data=take(name)
        accepted=[v for v in data if v['gap']>threshold]
        errors=[(v['request'],v['position']) for v in accepted if v['reference']!=v['candidate']]
        counts={}
        for j in range(4):
            stream=sorted([v for v in data if v['request']==j],key=lambda v:v['position'])
            counts[j]=next((i for i,v in enumerate(stream) if not v['strict']),len(stream))
        result[name]=dict(accepted=len(accepted),positions=len(data),false_accepts=errors,oracle_strict_prefix=list(counts.values()))
    out[str(arm)]=dict(training_threshold=threshold,cases=result)
write_json(r/'thresholds.json',dict(results=out,scope='Empirical margin threshold, fitted with zero errors on training, never used to commit tokens. Wrong034 tests actual draft errors. Passing finite samples cannot prove a safe future error bound.'))
