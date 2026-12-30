import json
from pathlib import Path
from spark_rsi.engine_code import pair_lock
from spark_rsi.bench import preflight,http_json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
data=dict(training_target_ms=read(r.parent/'margins/train/summary.json'),
          old_target_ms=read('runs/spark-code-043/replay/result.json')['cases']['train']['median_ms'],
          training_budget_ms=read('runs/spark-code-040/prefix/frontier.json')['cases']['train']['budget_ms'],
          gpu_peak_GBs=273,original_tp=2,each_gpu_usable_physical_GiB=121)
prompt="""Propose a falsifiable capacity and bandwidth calculation for replacing TensorFold TP=2 with two contiguous pipeline stages, on the same two physical nodes. Each stage holds both original tensor-parallel expert shards for its layers, and reproduces their computation and reduction order locally. The prompt wave and proposed continuation may be verified in one ideal batch. Four requests can be grouped. Stage 2 for a group waits for stage 1 and for stage 2 on prior groups. We have exact layer/expert masks per real request, 40 layers. State how to search splits and groupings, which bytes to count and what costs are missing. No assumption of perfect throughput from filling a pipeline or of a correct incoming draft in actual serving. Reply in JSON keys mechanism, cost_model, reject_if, quality_check, max 140 words. Training-only evidence: """+json.dumps(data)
cfg=read('domains/spark/engine-config.json');body=dict(model=cfg['model'],messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=1200,chat_template_kwargs={'thinking':False})
write_json(r/'proposer-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,150) as f:v=json.load(f)
write_json(r/'response.json',v)
s=v['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
write_json(r/'proposal.json',json.loads(s))
