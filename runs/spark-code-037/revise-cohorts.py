"""Feed back only training evidence on the cost of splitting expert work."""
import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

r = Path(__file__).parent
def read(p):
    return json.loads(p.read_text())
q = read(r/'feedback-input.json')
review = read(r/'next-review.json')
review.pop('rounds')
overlap = read(r.with_name('spark-code-036')/'overlap-budget.json')['cases']['train']
q['messages'].extend([
    dict(role='assistant',content=json.dumps(read(r/'next-proposal.json'))),
    dict(role='user',content='Revise this into the smallest diagnostic comparing two independent request cohorts, including overlap against a serial two-cohort control AND unsplit original. Include correct CUDA events, buffers, rank synchronization and causal constraints. No duplicate automatic credit for weight access. Any positive verified service improvement can be retained. The fivefold gate uses total same-quality elapsed time through all four EOS. Do not treat prior splits by prompt vs continuation as two request cohorts. Reply in JSON strings hypothesis, first_probe, falsify, retention. Training evidence '+json.dumps(dict(routes=review,prompt_vs_continuation=overlap)))])
write_json(r/'revised-input.json',q)
cfg=read(Path('domains/spark/engine-config.json'))
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',q,180) as response:
        raw=json.load(response)
write_json(r/'revised-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s)
assert all(isinstance(v.get(k),str) for k in ('hypothesis','first_probe','falsify','retention'))
write_json(r/'revised-proposal.json',v)
