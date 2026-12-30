"""Check both ranks and aggregate only paired native CUDA event measurements."""
import argparse
import json
import statistics
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--run',type=Path,default=Path(__file__).parent)
parser.add_argument('--reference',type=Path,default=Path('runs/spark-code-003/experiment-r2/train/0-baseline.json'))
args=parser.parse_args()
p=args.run
data=json.loads((p/'replay/profile.json').read_text())
refs=json.loads(args.reference.read_text())['rows']
assert {r['id']:r['engine']['token_sha'] for r in refs}=={r['name']:r['token_sha'] for r in data['head'] if 'reply' in r}
lens=[x['usage']['prompt_tokens'] for x in refs]
full,tail=sum(lens),sum(min(n,128) for n in lens)
report={}
for role,log in data.items():
    rows=[r for r in log if r.get('expert_replay')]
    keyed={(r['layer'],r['pair'],r['joined']):r for r in rows}
    assert len(rows)==len(keyed)==40*6*2
    stats={}
    for joined,arm in ((False,'separate'),(True,'joined')):
        times=[]
        for i in range(1,7):
            sample=[keyed[layer,i,joined] for layer in range(40)]
            assert all(r['rows']==(full if r['layer']<20 else tail) and r['words']==r['rows']*5120 and r['ms']>0 for r in sample)
            times.append(sum(r['ms'] for r in sample))
        those=[r for r in rows if r['joined']==joined]
        stats[arm]={'pairs_ms':times,'median_ms':statistics.median(times),
            'nonfinite':sum(x['nonfinite'] for x in those),'different_words':sum(x['different'] for x in those),
            'compared_words':sum(x['words'] for x in those),'max_abs':max(x['max_abs'] for x in those),
            'different_layers':sorted({x['layer'] for x in those if x['different']})}
    stats['paired_speedups']=[a/b for a,b in zip(stats['separate']['pairs_ms'],stats['joined']['pairs_ms'])]
    report[role]=stats
(p/'result.json').write_text(json.dumps(report,indent=2)+'\n')
for role,s in report.items():
    print(role,[(a,round(s[a]['median_ms'],2),s[a]['different_words'],s[a]['nonfinite'],s[a]['max_abs']) for a in ('separate','joined')],statistics.median(s['paired_speedups']))
