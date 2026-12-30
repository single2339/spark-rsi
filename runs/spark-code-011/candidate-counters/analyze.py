import json,csv
from pathlib import Path
p=Path(__file__).parent;out=p/'measure'
def read(p):return json.loads(Path(p).read_text())
baseline=read(p.parent/'full/measure/counters.json');raw=read(out/'profile.json')
answers=lambda prof:{x['name']:x['reply'] for x in prof['head'] if 'reply' in x}
assert answers(raw)==answers(read(p.parent/'full/measure/profile.json')) and len(answers(raw))==4
result={}
for role,log in raw.items():
    marks=[x for x in log if 'counter_round' in x]
    rounds=len(marks)//40
    assert len(marks)==40*rounds and [x['layer'] for x in marks]==list(range(40))*rounds
    assert max(x['rows'] for x in marks)>16 and max(x['rows'] for x in marks)<=20
    t=list(csv.reader(l for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('"')))
    rows=[dict(zip(t[0],r,strict=True)) for r in t[2:]]
    assert len(rows)==2*len(marks)
    sample=[]
    for i,x in enumerate(marks):
        assert x['counter_round']==i//40+1
        for j,kind in enumerate(('gate_up','down')):
            row=rows[2*i+j]
            assert 'grouped_cp_kernel' in row['Kernel Name'] and row['Kernel Name'].split('>(')[0].endswith(', '+str(j+1)) and row['profiler__replayer_passes']=='1'
            sample.append(dict(round=x['counter_round'],layer=x['layer'],rows=x['rows'],kind=kind,
                               fill=32*int(row['lts__d_sectors_fill_sysmem.sum'])))
    sums={k:sum(x['fill'] for x in sample if x['kind']==k) for k in ('gate_up','down')}
    result[role]=dict(samples=sample,rounds=rounds,fill=sum(sums.values()),by_kernel=sums,
                      baseline_fill=baseline[role]['total_fill'],relative_bytes=sum(sums.values())/baseline[role]['total_fill'])
(out/'counters.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:(v['rounds'],v['fill'],v['relative_bytes']) for k,v in result.items()})
