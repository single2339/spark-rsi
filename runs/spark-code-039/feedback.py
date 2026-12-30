"""Propose the next source probe from training traces and training service results."""
import json
from pathlib import Path
from spark_rsi.bench import preflight, http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(p): return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
score=read(r/'development/results.json')['train']
phase=read(r/'phases/analysis.json')
source=Path('runs/spark-code-001/upstream/zig/src/families/dsv41/exl3_experts.zig').read_text()
start=source.index('pub fn decode(')
info={
    'two_rank_train_service': {k:{n:v[n] for n in ('mean_gain','rps')} for k,v in score.items()},
    'ordinary_draft_control_native_train_ms':phase['reference_host_ms']['train'],
    'trace_native_train_ms':phase['trace_host_ms']['train'],
    'train_gpu_phase_ms':phase['head']['train'],
    'target_budget_ms_historical_train':355.633,
    'previous_controlled_findings':[
        'Splitting prompt groups adds 40.05% routed expert bytes. Flat NCCL changes call count but not per-rank payload or the number of GPU collective launches.',
        'Old decode 13 full target rounds: 119.15 GB unique per-round logical expert weights, 119.49 GB measured L2 sysmem fills, scan speed 242 GB/s. Different rounds can touch the same expert.',
        'Free correct future tokens put prompt+continuation through one hypothetical already-known forward in 792.72 ms. Real service has no oracle.',
        'Two chips each own a stripe of every expert. All four requests occupy just one TP=2 service.',
        'Lossless compression of sampled packed trellis pages saved 0 bytes, zero-block tests found zero blocks, and explicit inter-round prefetch failed service validation.',
        'Prior experiments changed output tiles, cp.async register limits, wider fixed draft windows, adaptive draft depths, grouped Q and O projections, branch verification, per-request NCCL submits, and greedy prompt heads. Some changed target output or regressed service.',
        'Model output must exactly match on novel requests and preserve temperature sampling. No pre-generated answers or input-specific cache shortcuts.'
    ]
}
question='''You are proposing a bounded TensorFold ENGINE source experiment for the measured four-request FIFO workload. Explain which measured phase and which specific kernel is on the critical path. Use the statistics, explain what bytes or arithmetic would actually be removed and why. Give one distinct implementable change or a new diagnostic that can falsify a substantial architectural opportunity. Do not offer a previously tested idea. State necessary layout and ordering assumptions that can be checked in source. Do not promise fivefold with the current execution plan. JSON object with strings mechanism, measurable_work, next_probe and falsify. 200 words maximum. The training trace reports milliseconds. expert_exclusive measures three expert projection names excluding overlap with other GPU kernels.\n'''
body=dict(model=cfg['model'],temperature=0,max_tokens=1700,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=question+json.dumps(info)+'\nExcerpt of actual target decode implementation:\n'+source[start:start+4900])])
write_json(r/'next-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as handle: response=json.load(handle)
write_json(r/'next-response.json',response)
s=response['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3): s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
proposal=json.loads(s)
assert all(isinstance(proposal.get(key),str) for key in ('mechanism','measurable_work','next_probe','falsify'))
write_json(r/'next-proposal.json',proposal)
