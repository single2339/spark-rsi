"""Propose the next experiment using only training/validation results and source facts."""
from pathlib import Path
import json
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
evidence={}
for split in ('train','validation'):
    f=r/'api'/split/'decision.json'
    if f.exists(): evidence[split]=read(f)['relative_gains']
evidence['fp32_train']=read(r/'train/result.json')['ranks']
evidence['phase_train']={role:read('runs/spark-code-024/warm/train/result.json')[role]['exclusive_ms'] for role in ('head','worker')}
dispatch=[json.loads(line) for line in (r/'api/dispatch.jsonl').read_text().splitlines()]
marks=[json.loads(line) for line in (r/'api/kernel-dispatch.jsonl').read_text().splitlines()]
assert len(dispatch)==len(marks)
for split in ('train','validation'):
    records=[]
    ids={row['id'] for row in read(r/'workloads.json')[split]}
    numbers={'baseline':0,'candidate':0}
    for call,mark in zip(dispatch,marks):
        if set(call['ids'])!=ids:continue
        arm='candidate' if len(mark['ranks']['head'])==2 else 'baseline'
        sample=read(r/'api'/split/f'{numbers[arm]}-{arm}.json')
        numbers[arm]+=1
        records.append(dict(arm=arm,merged=call['groups']['head'],burst_ms=round(1000*sample['metrics']['elapsed_s'],2),max_engine_ms=round(1000*max(x['engine']['seconds'] for x in sample['rows']),2)))
    evidence[split+'_batches']=records
query="""You are the TensorFold engine code proposer. Select one next experiment from the supplied train/validation data for two GB10 ranks. Never use holdout cases. Newly tested code separated 384 routed experts from the shared expert and ported an M-tiled EXL3 kernel for gate/up, preserving original FP32 summation and output slots. Decode still uses the native 3-kernel fused path, while grouped prefill down uses grouped_rows, one split. The same checkpoint, quality, naturally finished answers and four-request FIFO must be preserved. Fivefold throughput relative to original is the objective; give an explicit ceiling for the change you choose, without assuming local speedups translate linearly. You can suggest a different architecture or a more targeted exact change. Historical train evidence found a perfect draft alone insufficient, and the quantized weights are already near byte-uniform. New experiments must not retry previously failed generic block-size/extra-copy tweaks. Paired client goodput is the promotion metric and failed stages stay rejected. Short requests may split across an idle 4ms coalescing window; distinguish that from time outside the engine and avoid imputing missing timings. Give ONE testable native change with a specific kernel or data dependency, implementation scope, control and credible falsifier. Think about second-order consequences for whole-burst cold latency and memory traffic. Mark unmeasured claims as hypotheses. Return a concise JSON object with target, change, hypothesis, measurement, ceiling, reject_if. No test inputs or outputs are available."""
query += " Code review rejected the first idea. expert_gather times NCCL after down_combine; it is required and no down-input gather exists. gateup_epilogue performs SwiGLU and the original signs/rotation into sc.xd; down cannot consume raw gate/up output. Derive a feasible change from the actual source below. A candidate could replace just the grouped down projection consuming sc.xd, retaining the original slot order, native shared expert and weighted combine and NCCL. State the control precisely: native K=1152, N=5120, 32-row work list, 4 warps, one split; legal formats must come from actual loaded rank widths. Make no arbitrary numeric whole-service ceiling: give a formula for an upper bound in terms of the actual measured down share. Specify the benchmark to measure this share and projected benefit before promotion."
query += Path('runs/spark-code-024/parent-src/zig/src/families/dsv41/exl3_experts.zig').read_text().split('    // down: grid')[1].split('/// experts_grouped.cuh')[0]
payload=dict(model=cfg['model'],temperature=0,max_tokens=800,chat_template_kwargs=dict(thinking=False),messages=[dict(role='user',content=query+'\n'+json.dumps(evidence))])
write_json(r/'revised-input.json',payload)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as res:raw=json.load(res)
write_json(r/'revised-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
obj=json.loads(s);assert all(k in obj for k in ('target','change','hypothesis','measurement','ceiling','reject_if'))
write_json(r/'revised-proposal.json',obj)
