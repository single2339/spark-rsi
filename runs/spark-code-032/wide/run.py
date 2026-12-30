import json,sys
from pathlib import Path
from statistics import mean
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
from spark_rsi.evolve import write_json
r=Path(__file__).parent;read=lambda p:json.loads(Path(p).read_text())
def rec(p):return [json.loads(l) for l in p.read_text().splitlines() if l.startswith('{')]
order=[20,48,20,48,48,20,48,20,20,48]
for split in ('train','transfer'):
    ref=Path('runs/spark-code-029/trace');p=read(ref/(split+'-protocol.json'));req=p['requests']
    truth={x['name']:x for x in rec(ref/split/'head.log') if 'reply' in x}
    jobs=[{**q,'name':f'g{g}-q{j}','oracle':truth[q['name']]['reply'],'expect_sha':truth[q['name']]['token_sha'],'oracle_cap':cap} for g,cap in enumerate(order) for j,q in enumerate(req)]
    binary=read(r/'trace-build.json')['sha256'];profile={**p['profile'],'drafts':0,'round_rows':20}
    write_json(r/(split+'-protocol.json'),dict(requests=jobs,order=order,binary=binary,profile=profile,scope='Training/retired diagnostics only. No normal service switches. Diagnostic binary reserves 48 rows on both ranks; each actual call capped as assigned. Known future IDs supplied as an untrusted copy proposal. All outputs must be ordinary target predictions, including EOS. Exclude warmups.'))
    out=r/split
    if not (out/'head.log').exists():replay(read('domains/spark/engine-config.json'),profile,binary,jobs,out)
    head=rec(out/'head.log');done=[x for x in head if 'reply' in x];assert len(done)==40
    for x in done:
        t=truth[req[int(x['name'].split('-q')[1])]['name']]
        assert x['reason']=='stop' and x['equal'] and (x['reply'],x['token_sha'])==(t['reply'],t['token_sha'])
    groups=[x for x in head if 'engine_ns' in x];assert [x['group'] for x in groups]==list(range(1,11))
    widths=[[] for _ in order]
    for x in head:
        if 'wide_verify_rows' in x:widths[int(x['first'].split('-q')[0][1:])].append(x['wide_verify_rows'])
    for g,(w,cap) in enumerate(zip(widths,order)):
        assert len(w)==groups[g]['rounds'] and 0<max(w)<=cap
    assert any(max(w)>32 for w,cap in zip(widths,order) if cap==48)
    means={str(cap):dict(whole_ms=mean(x['engine_ns'] for j,x in enumerate(groups) if j>=2 and order[j]==cap)/1e6,
                         verify_ms=mean(x['verify_ns'] for j,x in enumerate(groups) if j>=2 and order[j]==cap)/1e6) for cap in (20,48)}
    write_json(out/'result.json',dict(answers=40,means=means,groups=groups,widths=widths));print(split,means,widths[:2],flush=True)
