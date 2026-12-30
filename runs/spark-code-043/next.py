"""Ask the serving model for one falsifiable follow-up using the training split only."""
import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
train=read(r/'replay/result.json')['cases']['train']
train['current_service_paired_gain']=read(r/'development/results.json')['train']['035-vs-tail']['mean_gain']
text="""You are proposing the next TensorFold engine CODE experiment on two DGX Sparks with a TP2 EXL3 sparse target, naturally completed responses and exact verification. A training-only factorial measurement times the whole 40-layer joint verifier with true proposed continuations. Replay modes replace expensive operations by copies of known exact activations ONLY to measure their contribution. No replayed values, ground truth, or held-out prompts may be used at serving time. The budget covers the complete online request including proposal cost. Previous single-kernel, sparse draft, full vocabulary argmax, RDMA, dual-stream 2-cohort overlap, grouped AllGather and exact repeated-input tests failed to deliver fivefold service throughput. Use these numbers to propose ONE implementable, materially different source experiment. Specify the first measurement that can rule it out before writing a new backend. Include what part of the measured cost it can plausibly remove, and which work remains. Do not claim 5x. Give JSON with mechanism, predicted_cost_removed, residual_cost, falsification_test, quality_gate. Maximum 160 words. Training measurements in milliseconds: """+json.dumps(train)
cfg=read('domains/spark/engine-config.json')
body=dict(model=cfg['model'],messages=[dict(role='user',content=text)],temperature=0,max_tokens=1600,chat_template_kwargs={'thinking':False})
write_json(r/'next-proposer-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,150) as f:response=json.load(f)
write_json(r/'next-response.json',response)
v=response['choices'][0]['message']['content'].strip()
if v.startswith(chr(96)*3):v=v.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
write_json(r/'next-proposal.json',json.loads(v))
