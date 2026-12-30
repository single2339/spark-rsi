"""Check dependency and exact tie / NaN semantics before asking for an implementable revision."""
import itertools,json,math
from pathlib import Path
from spark_rsi.evolve import write_json
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def oracle(xs):
    best=0
    for i,v in enumerate(xs):
        if v>xs[best]: best=i
    return best
def reduced(xs):
    if math.isnan(xs[0]): return 0
    reduced=[]
    for start in (0,2):
        local=[i for i in range(start,start+2) if not math.isnan(xs[i])]
        if local: reduced.append(max(local,key=lambda i:(xs[i],-i)))
    return max(reduced,key=lambda i:(xs[i],-i))
vals=[-math.inf,-1.0,-0.0,0.0,1.0,math.inf,math.nan]
count=0;naive_errors=0
for xs in itertools.product(vals,repeat=4):
    assert reduced(xs)==oracle(xs)
    i,j=oracle(xs[:2]),2+oracle(xs[2:])
    naive_errors+=int((j if xs[j]>xs[i] else i)!=oracle(xs)); count+=1
phase=read(r/'phases/analysis.json')['head']['train']
total=sum(read(r/'member-tiles/result.json')['groups'][1]['round_rows'])
review=dict(reject='Later target attention consumes preceding layer target MoE outputs and token identities from the draft. The existing DAG cannot move nine verifies into earlier draft calls.',
    aggregate_draft_elapsed_ms=phase['draft']['elapsed'],draft_no_recorded_device_activity_ms=round(phase['draft']['elapsed']-phase['draft']['device_active'],4),
    verified_head_source='round.zig projects each rank vocabulary shard, gathers FP32 rows, then copies each rank into row-major logits. lanes.zig chooses all-greedy only AFTER this forward.',
    target_rows_warm_batch=total,vocab_from_supported_config=129280,fp32_bytes_per_rank=total*64640*4,pair_bytes_per_rank_if_8B=total*8,
    finite_nan_inf_ties_reference_rows=count,naive_local_argmax_failures=naive_errors,
    exact_rule='If global logit zero is NaN return token 0. Else exclude NaNs, allow -inf, select larger value followed by smallest GLOBAL token id, ignore invalid shard. NaN at local offset 0 of rank1 must not hide a valid later winner. Sampling and logits diagnostics still use the full tensor.')
write_json(r/'dependency-review.json',review)
cfg=read('domains/spark/engine-config.json')
question='''Your schedule that moves future target attention into earlier draft calls fails causal dependencies. Use this source audit and independent CPU check to design the next narrow source patch: compact cross-rank exact argmax for all-greedy target VERIFY only. Specify where both ranks get the mode before verify, what flags / consumers force the original full-logit path, how to resolve NaN and ties, and a falsifiable quality and service experiment. Eight bytes per row is a design target; explain validity encoding. Eliminate only transport/reorder, retain full local projections, do not claim fivefold. Answer JSON strings mechanism, correctness, next_probe and falsify, under 180 words.\n'''
body=dict(model=cfg['model'],temperature=0,max_tokens=1500,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=question+json.dumps(review))])
write_json(r/'bounded-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp: answer=json.load(resp)
write_json(r/'bounded-response.json',answer)
s=answer['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
obj=json.loads(s)
assert all(isinstance(obj.get(k),str) for k in ('mechanism','correctness','next_probe','falsify'))
write_json(r/'bounded-proposal.json',obj)
