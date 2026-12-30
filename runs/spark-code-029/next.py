import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.evolve import write_json
from spark_rsi.engine_code import pair_lock
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
rows=read(r/'row-comparison.json')['train']
sc=read(r/'train-score.json');bounds=read(r/'edge-bound.json')['train']
bytes_=read(r/'route-pairs/train-result.json')
api=read(r/'api/decision.json')
evidence=dict(native_rows=rows,extensions={k:{f:x for f,x in v.items() if f!='details'} for k,v in sc.items()},edge_oracle=dict(extra=bounds['correct_extra_at_most'],next_native_batches=bounds['next_native_batches_coverable']),selected_packed_bytes=bytes_['means'],api={k:api[k] for k in ('train','validation') if k in api},warm_original_prefill_ms=658.3,warm_original_name='023',training_goal_ms=349)
phase=read('runs/spark-code-028/train/profile.json')
evidence['decode_clock']={role:next(x['round_clock_us'] for x in phase[role] if 'round_clock_us' in x) for role in ('head','worker')}
evidence['warm_prefill_phase_ms']=read('runs/spark-code-024/warm/train/result.json')['head']['exclusive_ms']
query="""You are RSI's next TensorFold code proposer on two GB10 TP ranks. Work only from training and validation. Target FIVEFOLD end-to-end goodput over the original deployed engine, four FIFO requests, same checkpoint and exact verified answers. Distinguish measured local effects from end-to-end. New experiment clipped terminal neural drafts; longer recycled drafts have a numeric upper bound. Historic evidence already rejected skipping duplicate committed rows (zero), L2 weight residency (at most 0.275 percent on the old training trace), copying shared prefix (6/414 rows), exact zero blocks after rotation (none), and general lossless compression of packed weights (zstd and DEFLATE both enlarged stratified samples, byte entropy >7.9998 bits). Pure memory scanning was near MoE decode speed. A perfect draft alone cannot solve measured prefill. Do not suggest the same tile-size grid/branch/recycling/cache work. Consider an algorithm that changes the actual serialized data dependencies or work in BOTH prefill and target verification. Examples to evaluate critically include removing distinct host or device control dependencies around Engram I/O, and weight representation transformations. Native round.engramAhead already submits both Engram layers before they are used. Report the training ceiling using corresponding timings, and do not equate logical selection with actual DRAM traffic. Return JSON verdict, target, source_dependency, first_measurement, reject_if. Name ONE previously unmeasured plausible mechanism, or state insufficient evidence. Include a cheap falsifier before compiling. Do not assume unknown byte savings. Maximum 80 words per field."""
payload=dict(model=cfg['model'],temperature=0,max_tokens=1500,chat_template_kwargs=dict(thinking=False),messages=[dict(role='user',content=query+'\n'+json.dumps(evidence))])
write_json(r/'next-input.json',payload)
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as res:raw=json.load(res)
write_json(r/'next-response.json',raw);s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
obj=json.loads(s);assert all(k in obj for k in ('verdict','target','source_dependency','first_measurement','reject_if'))
write_json(r/'next-proposal.json',obj);print(obj)
