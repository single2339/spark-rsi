import json,time
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock,ssh
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
assert read(r/'release-decision.json')['deployed']
ref=read(r/'SMALL_PADDED/historical/result.json')['rows'][:3]
prompts=read(r/'historical-protocol.json')['independent']
rows=[]
with pair_lock():
    bench.preflight(cfg)
    for k,v in read(r/'release/images.json').items():
        assert ssh(v['host'],'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==v['binary']
    for p in [prompts[0],*prompts,*prompts]:
        idx=prompts.index(p)
        x=bench.request_task(cfg,dict(id=str(idx),prompt=p,max_tokens=768,check='exact',expected=''),time.monotonic())
        y=ref[idx]
        assert all(x[k]==y[k] for k in ('text','finish_reason','usage')) and x['engine']['token_sha']==y['engine']['token_sha']
        x.pop('ok');rows.append(x)
    live=bench.preflight(cfg)
rows=rows[1:];n=sum(x['usage']['completion_tokens'] for x in rows)
d=dict(rows=rows,health=live['health']['status'],tps=(n-len(rows))/sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in rows),e2e=n/sum(x['e2e_s'] for x in rows),mean_ttft_s=sum(x['ttft_s'] for x in rows)/len(rows))
write_json(r/'release/production-test.json',d);print({k:v for k,v in d.items() if k!='rows'})
