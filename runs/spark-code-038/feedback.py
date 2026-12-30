"""Choose the next source experiment using only training data, including GPU overlap."""
import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
d=read(r/'development/results.json')['train']
route=read(r/'routes/result.json')['cases']['train']
data=dict(service_train={k:{f:v.get(f) for f in ('mean_gain','mismatches','rps')} for k,v in d.items()},prefill_logical_bytes=route['cuts'],
          target_fivefold_ms=355.633,free_correct_proposal_forward_ms=792.719,
          incumbent_last_first_content_ms=743.135,
          free_proposal_phase_ms=read(r.with_name('spark-code-035')/'phases/train/result.json')['ranks']['head']['mean_ms'])
data['two_by_two_oracle_bound_train']=read(r/'routes/lower-bound.json')['cases']['train']
timeline=r/'timeline/summary.json'
if timeline.exists():data['real_train_kernel_timeline']=read(timeline)
source=(r/'parent-source/zig/src/families/dsv41/model.zig').read_text()
s=source.index('                try prompt.attnMixes(e, ch, li);',source.index('    pub fn fillGroup('))
snippet=source[s:source.index('            for (states) |*state| prompt.endLayer',s)]
q='''Select ONE genuinely different source-code experiment for four real FIFO requests ending naturally on this two-rank TensorFold service. Explain what measurable work is REMOVED, not simply moved between streams; note any added communication. Existing split-cohort test lost vs keeping expert rows together. A free, correct draft alone cannot close the gap; still accept smaller verified improvements. Keep exact target verification, exact sampled fallback and charge prompt, draft, validation and response time. Avoid assumptions of free future routes, exact early exit, cached answers, or changes to user prompts. Candidates can change expert data representation losslessly, exact scheduling of independent communication or target algorithm. Do not promise 5x. Specify a bounded next experiment and an offline check possible on actual captured routes or timings. Respond with JSON strings mechanism, measurable_work, next_probe, falsify; under 190 words.
Training only: '''
body=dict(model=cfg['model'],temperature=0,max_tokens=1900,chat_template_kwargs={'thinking':False},
          messages=[dict(role='user',content=q+json.dumps(data)+'\nCurrent ordinary service source:\n'+snippet)])
write_json(r/'next-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as resp: raw=json.load(resp)
write_json(r/'next-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s)
assert all(isinstance(v.get(k),str) for k in ('mechanism','measurable_work','next_probe','falsify'))
write_json(r/'next-proposal.json',v)
