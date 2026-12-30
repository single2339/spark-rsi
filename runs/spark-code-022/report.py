from pathlib import Path
from statistics import geometric_mean
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
s=read(r/'result.json')
def stats(folder):
    arms=[[read(folder/f'{i}-{arm}.json') for i in range(4)] for arm in ('baseline','candidate')]
    for runs in arms:
        assert all(len(x['rows'])==4 and not x['faults'] and x['metrics']['quality_pass_rate']==1 for x in runs)
    a,b=arms
    ratio=[y['metrics']['goodput_rps']/x['metrics']['goodput_rps'] for x,y in zip(a,b)]
    times=[sum(x['metrics']['elapsed_s'] for x in arm) for arm in arms]
    result=dict(goodput_over_total_time=[16/t for t in times],paired_mean=sum(ratio)/len(ratio),paired_geometric=geometric_mean(ratio),
                total_time_ratio=times[0]/times[1],paired=[v-1 for v in ratio])
    assert abs(result['paired_mean']-(1+read(folder/'decision.json')['mean_gain']))<1e-12
    return result
groups={'train':r/'api/train','validation':r/'validation','deployed':r/'original-audit'}
if 'test' in s:groups['independent']=r/'test'
data={key:stats(folder) for key,folder in groups.items()}
write_json(r/'timings.json',data)
print({key:[round(x['paired_mean'],4),round(x['total_time_ratio'],4)] for key,x in data.items()})
