from pathlib import Path
import json
from spark_rsi.bench import http_json,preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
lens=read(r/'lens/result.json');native=read(r/'native/result.json')['sets']['train'];service=read(r/'development/results.json')['train']['035-vs-reuse']
data=dict(weight_cache=read(r/'identity/result.json')['cases']['train'],training_service_paired_gain=service['mean_gain'],
    matched_engine_paired_gain=native['mean_gain'],training_shallow={key:{k:v[k] for k in ('correct_positions','positions','accepted_non_eos_prefix','full_correct_including_eos','prompt_only_first_correct')} for key,v in lens['cases']['train'].items()},
    prior_training_target_ms=355.63,known_target_layers=40,dspark_taps=[37,38,39])
text="""You are the RSI proposer for a two-rank TensorFold engine. Use only these training measurements. Our objective is at least five times the original complete FIFO research request throughput with identical weights, correct tokens through EOS, mixed sampling fallback, independent test, rollback. We have tested the expensive full target, a free oracle prompt+tail forward, fixed or widened draft windows, cross-lane fusion, local argmax, exact input memoization, naive prompt copying, scalar affine and rank-32 shallow drafts. Do not infer a full winner from individual correct tokens. Choose exactly one next falsifiable ENGINE experiment with a materially different mechanism, designed to avoid compulsory expert reads. If proposing an approximate computation, put it in a provisional drafter, include all prompt-only startup dependencies and full mandatory verification cost. Acknowledge if your candidate needs new training. Existing target DSpark requires genuine deep taps and cannot be a free prompt-only model. No new pretrained models are currently installed, no external machine, no stored answers, no request-specific heuristics. You may instead propose an exact sample-level impossibility test for a DIFFERENT way to reduce expert reads on these GPUs. Give measurable precondition, instrumented source point, observable that would falsify it, and whether it is an upper-bound probe or serving code. Return a JSON object with keys mechanism, precondition, source, falsify, scope, under 160 words."""
cfg=read('domains/spark/engine-config.json');body=dict(model=cfg['model'],messages=[dict(role='user',content=text+'\n'+json.dumps(data))],temperature=0,max_tokens=1100,chat_template_kwargs={'thinking':False})
write_json(r/'next-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,170) as resp:answer=json.load(resp)
write_json(r/'next-response.json',answer);s=answer['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
proposal=json.loads(s);assert all(isinstance(proposal.get(k),str) for k in ('mechanism','precondition','source','falsify','scope'))
write_json(r/'next-proposal.json',proposal)
