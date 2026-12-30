"""Paired CUDA events only. Validate all written gate and up values before comparing times."""
from pathlib import Path
import hashlib,json,statistics as stats,sys
from spark_rsi.evolve import write_json
r=Path(__file__).parent
sub=sys.argv[1] if len(sys.argv)>1 else 'measure'
p=r/sub
def read(p): return json.loads(p.read_text())
data=read(p/'profile.json')
orig=read(Path('runs/spark-code-009/replay/profile.json')) if sub=='measure' else read(r/'transfer-baseline/profile.json')
def replies(d):return {x['name']:x['reply'] for x in d['head'] if 'reply' in x}
assert len(replies(data))==4 and replies(data)==replies(orig)
all_nodes={}
for role in ['head','worker']:
    obs=[x for x in data[role] if 'gate_short_rows' in x]
    assert len(obs)==240 and {x['layer'] for x in obs}==set(range(40))
    assert all(x['words']==x['rows']*7*1152*2 and x['ms']>0 for x in obs)
    summary={}
    for arm in (0,16,32):
        totals=[];by_rows={};pairs=[];errors=nonfinite=0;words=0
        for l in range(40):
            z=[x for x in obs if x['layer']==l and x['gate_short_rows']==arm]
            assert len(z)==2 and z[0]['rep']+z[1]['rep']==5
            a=stats.mean(x['ms'] for x in z)
            totals.append(a)
            by_rows[z[0]['rows']]=by_rows.get(z[0]['rows'],0)+a
            errors+=sum(x['different'] for x in z);nonfinite+=sum(x['nonfinite'] for x in z)
            words+=sum(x['words'] for x in z)
            pairs.append([x['ms'] for x in z])
        summary[arm]=dict(ms=sum(totals),by_rows=by_rows,different=errors,nonfinite=nonfinite,compared_words=words,per_layer=totals,pass_totals_ms=[sum(v[i] for v in pairs) for i in range(2)])
    all_nodes[role]=summary
eligible=[arm for arm in (16,32) if all(
    all(arms[z]['different']==arms[z]['nonfinite']==0 for z in (0,arm)) and
    arms[arm]['ms']<arms[0]['ms'] and all(a<b for a,b in zip(arms[arm]['pass_totals_ms'],arms[0]['pass_totals_ms']))
    for arms in all_nodes.values())]
win=min(eligible,key=lambda arm:max(v[arm]['ms']/v[0]['ms'] for v in all_nodes.values())) if eligible else None
write_json(p/'summary.json',dict(eligible=eligible,selected=win,nodes=all_nodes,matching_replies=4))
print({role:{k:(round(a['ms'],2),a['different'],a['nonfinite'],a['by_rows']) for k,a in arms.items()} for role,arms in all_nodes.items()},win)
