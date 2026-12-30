"""Ask the local proposer for a follow-up to the measured training and validation gates."""
from pathlib import Path
import json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
from spark_rsi.bench import http_json,preflight
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
evidence={phase:read(r/'api'/phase/'decision.json')['relative_gains'] for phase in ('train','validation')}
evidence['external_abi']=read(r/'external-abi.json')
evidence.update(warm_experts_per_rank_ms=[341.8,342.4],warm_total_ms=[666.7,666.4],training_gate_tiles=read('runs/spark-code-018/route/summary.json')['bytes'])
query="""The newest last-layer-only experts candidate was rejected at the validation gate. Use only the supplied train/validation results. Propose one follow-up native experiment spanning all 40 layers. The target is fixed 4-way FIFO with full exact outputs on GB10. The incoming gate/up kernel's arithmetic is a hot component. A recent open-source CUDA implementation (Zeuss5/cuda-exl3 commit 6a1ffc34866e23f484574ce1922a8bca93eb33b2, gemm.cu) accepts contiguous per-layer equal-bit-width expert slabs and one codebook per launch. Its stock fused weighted combine accumulates in bf16, whereas our original applies the FP32 partials in slot order. TensorFold already stores expert trellises contiguously per projection, but mixed bit widths including shared experts must be checked and activation and trellis ordering must match. The upstream exl3_moe_gemm() publicly returns only FP16 or BF16 after svh, even when its internal accumulation uses FP32. Its stock call is ineligible. Propose an isolated adaptation that emits raw FP32 partials before the foreign epilogue, or explicitly reject the adaptation with a testable reason. Compare the unfused gate/up projection using real captured TensorFold inputs, original codebook and weights on each rank, retaining the incumbent down/combine and accumulators. Include a falsifier that rejects an unsupported kernel/precision/shape before timing. No speedup is yet measured for this. Distinguish how far an isolated win could travel toward a fivefold end-to-end gain. Return only a short JSON object with hypothesis, experiment, quality_gate and rejection_rule, under 180 words."""
query += " Your first candidate was screened out by its own rule: all 120 full slabs are mixed on both ranks. But in ALL 120, excluding just the one shared expert makes the 384 routed experts uniform. Revise the experiment to run only those 384 through a raw-FP32 candidate and keep the shared contribution on the original kernel. Specify exactly how to retain the original row and slot order. Compare their combined output against the all-native path on both ranks. Charge separate shared work, bucketing, padding, gather/scatter and launch overhead. Do not reject solely because the already separated shared expert has another width."
payload=dict(model=cfg['model'],messages=[dict(role='user',content=query+'\n'+json.dumps(evidence))],temperature=0,max_tokens=650,chat_template_kwargs=dict(thinking=False))
write_json(r/'next-revised-input.json',payload)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as resp:raw=json.load(resp)
write_json(r/'next-revised-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
obj=json.loads(s)
assert {'hypothesis','experiment','quality_gate','rejection_rule'}<=obj.keys()
write_json(r/'next-revised-proposal.json',obj)
