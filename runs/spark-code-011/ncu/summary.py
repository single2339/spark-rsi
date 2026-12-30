import json,csv,sys
from pathlib import Path
root=Path(__file__).parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'measure'
expected=json.loads(Path('runs/spark-code-006/routes-16/profile.json').read_text())
actual=json.loads((out/'profile.json').read_text())
gold=lambda data: {x['name']:x['reply'] for x in data['head'] if 'reply' in x}
assert len(gold(expected))==4 and gold(actual)==gold(expected)
result={}
for role in ('head','worker'):
    t=list(csv.reader(l for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('"')))
    records=[dict(zip(t[0],r,strict=True)) for r in t[2:]]
    marks=[x for x in actual[role] if 'counter_round' in x]
    refs=[x for x in expected[role] if 'decode_route' in x]
    assert len(records)==2*len(marks) and len(marks) in (6,520)
    samples=[]
    for i,x in enumerate(marks):
        ref=refs[(x['counter_round']-1)*40+x['layer']]
        assert (x['layer'],x['rows'])==(ref['decode_route'],ref['rows'])
        for j,kind in enumerate(('gate_up','down')):
            row=records[2*i+j]
            assert 'grouped_cp_kernel' in row['Kernel Name'] and row['Kernel Name'].split('>(')[0].endswith(', '+str(j+1)) and row['profiler__replayer_passes']=='1'
            samples.append(dict(round=x['counter_round'],layer=x['layer'],rows=x['rows'],kind=kind,
                                logical=ref[kind],fill=32*int(row['lts__d_sectors_fill_sysmem.sum'])))
    total=lambda key:sum(r[key] for r in samples)
    result[role]=dict(total_fill=total('fill'),total_weight=total('logical'),ratio=total('fill')/total('logical'),samples=samples)
(out/'counters.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:(v['total_fill'],v['total_weight'],v['ratio']) for k,v in result.items()})
