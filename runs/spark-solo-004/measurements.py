import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
rows=read(r/'solo-003/screen/result.json')['rows']
rep=[x for x in rows if x['rep']==0]
summary={}
for path in [r/'phases',*r.glob('*/phases')]:
    entries=read(path/'profile.json')
    requests=[x for x in entries['head'] if 'token_sha' in x]
    assert len(requests)==3 and all(x['token_sha']==rep[int(x['name'])]['engine']['token_sha'] and x['tokens']==rep[int(x['name'])]['usage']['completion_tokens'] and x['reason']=='stop' for x in requests)
    timing={}
    for role,data in entries.items():
        clocks=next(x['round_clock_us'] for x in data if 'round_clock_us' in x)
        times={k:v[0] for k,v in clocks.items() if isinstance(v,list) and not k.startswith('L')}
        timing[role]=dict(rounds=clocks['rounds'],target_clock_ms=sum(times.values())/1000,expert_ms=times['moe']/1000,expert_share=times['moe']/sum(times.values()))
    summary[path.relative_to(r).as_posix()]=timing
for path in r.glob('*/screen/result.json'):
    data=read(path)
    xs=data['rows']
    count=sum(x['usage']['completion_tokens']-1 for x in xs)
    time=sum((x['usage']['completion_tokens']-1)*x['tpot_s'] for x in xs)
    rounds=sum(x['speculative']['rounds'] for x in xs)
    summary[path.parent.parent.name]=dict(quality=data['match'],scores=data['scores'],rounds=rounds,accepted=sum(x['speculative']['accepted'] for x in xs),drafted=sum(x['speculative']['drafted'] for x in xs),ms_per_round=time*1000/rounds,output_per_round=count/rounds,needed_at_120=120*time/rounds)
write_json(r/'measurements.json',summary)
print(json.dumps(summary,ensure_ascii=False,indent=2))
