import json,sqlite3
from pathlib import Path
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent; read=lambda p:json.loads(Path(p).read_text())
info={}
for rank in ('head','worker'):
    with sqlite3.connect(f'runs/spark-code-039/phases/trace/{rank}.sqlite') as db:
        sql="select s.value,k.gridX,k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where s.value IN ('rsi_prefill_begin','tf_ds_f16_to_f32_kernel','rsi_prefill_end') order by k.start"
        batches=[];active=False
        for name,grid,a,b in db.execute(sql):
            if name=='rsi_prefill_begin': batches.append([]);active=True
            elif name=='rsi_prefill_end':active=False
            elif active and grid==7680:batches[-1].append((b-a)/1e6)
        info[rank]=[dict(calls=len(v),sum_ms=sum(v)) for v in batches[1:3]]
        assert len(batches)==6 and all(len(v)==160 for v in batches[1:3])
p=Path('runs/spark-code-038/parent-source/zig/src/families/dsv41/prompt.zig').read_text()
key=p.index('pub fn routeMoe')
text='''Propose one source change in TensorFold TP2 to eliminate repeated conversions of the same router weights within one grouped prefill layer. Inputs may be short and take rowmmGate (no conversion), or long and use cuBLAS. Groups create each ch as a shallow copy of m.ch; gate_f is a dedicated scratch pointer and the only write to this pointer is in routeMoe. All group operations are enqueued on one stream. Keep the single-request fallback, per-request matmul shapes, sampler, tensor types and routing identical. No persistent GPU allocation, cache across groups, or other state sharing. Provide JSON with fields mechanism, first_long_row, invalidation, test. Under 150 words. Training per-rank trace and actual router code follow.\n'''+json.dumps(info)+p[key:key+1220]
cfg=read('domains/spark/engine-config.json')
body=dict(model=cfg['model'],messages=[dict(role='user',content=text)],temperature=0,max_tokens=800,chat_template_kwargs={'thinking':False})
write_json(r/'proposer-input.json',body);write_json(r/'training-router-cost.json',info)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,150) as handle:answer=json.load(handle)
write_json(r/'response.json',answer);s=answer['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
proposal=json.loads(s);assert all(isinstance(proposal.get(k),str) for k in ('mechanism','first_long_row','invalidation','test'))
write_json(r/'proposal.json',proposal)
