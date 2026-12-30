"""Send the training falsifier back to RSI and persist the verdict on the proposed patch."""
import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.evolve import write_json
from spark_rsi.engine_code import pair_lock
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
evidence=read(r/'train/result.json')
assert evidence['answers_exact']==4 and evidence['ranks_match']
proposal=read(r.parent/'next-proposal.json')
if not evidence['previously_executed_identical_causal_rows']:
    write_json(r/'decision.json',dict(recommended='023',skip_redundant_verifier_row_patch=True,measured_training_removable_rows=0,training_removable_time_for_this_mechanism_ms=0,reason='No verifier row in any slot repeated its complete causal prefix on training.'))
cfg=read('domains/spark/engine-config.json')
question="""Evaluate your proposal against actual dual-rank TRAIN results. The trace recorded every verifier row's slot, absolute position and exact causal token prefix plus native keep boundaries. The two ranks matched. Enforce the proposed reject condition. Prior training evidence: 119 GB selected expert weights in 13 decode rounds, empirically near pure read at about 242 GB/s; complete prompt-prefix sharing could save only 6 of 414 training rows. A whole grouped-prefill down elimination would give 1.070x at best on 023 training. State whether the existing data support any 5x candidate. If you can identify a materially different, falsifiable architecture hypothesis, name one and specify what must first be measured. Repeating a disproven cache or branch is invalid. If none is supported, say so explicitly. Do not invent measured gains. No change in weights or model quality, no test data or answer caching. JSON only, verdict, evidence, next_hypothesis, experiment. Up to 55 words per field."""
payload=dict(model=cfg['model'],temperature=0,max_tokens=1000,chat_template_kwargs=dict(thinking=False),messages=[dict(role='user',content=question+'\n'+json.dumps(dict(previous=proposal,train=evidence)))])
write_json(r/'feedback-input.json',payload)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as res:reply=json.load(res)
write_json(r/'feedback-response.json',reply)
s=reply['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
obj=json.loads(s);assert all(k in obj for k in ('verdict','evidence','next_hypothesis','experiment'))
write_json(r/'feedback.json',obj)
