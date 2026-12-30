"""Return the measured tile result to the proposer without validation or test labels."""
import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p): return json.loads(Path(p).read_text())
e=read(r/'member-tiles/result.json')['cases']['train']
trace=read(r/'phases/analysis.json')['head']['train']
last=read(r/'next-proposal.json')
cfg=read('domains/spark/engine-config.json')
prompt='''Review your previous group_cp trellis reread idea against the new real target-member evidence. A place is unique by expert. Different K splits cover disjoint K coordinates. Two active 16-member tiles for one expert can reread weights. The totals below are logical packed bytes, NOT physical memory traffic. Summarize the measured decision and propose ONE different specific exact source experiment. The frozen service uses two TP stripes of each expert; full expert weights must still be supplied. Do not use relative runtime of unrelated kernels as a speed target. Turning off native prefetch regressed. Existing DSpark has 9 target verifies, 12 draft calls for this training burst. Previous experiments on K width, shared expert prefetch, block tiling, group collectives, and oracle verification have already been tested. Consider a source experiment that changes how much non-expert or expert work is performed across the ordinary prefill & verification phases. Must keep same target, prompts, natural EOS, no oracle, exact greedy and sampled fallback. Give concrete offline or device falsification and a baseline. No claims of fivefold. JSON strings decision, next_change, precondition, falsify; under 160 words.
'''
body=dict(model=cfg['model'],temperature=0,max_tokens=1600,chat_template_kwargs={'thinking':False},messages=[dict(role='user',content=prompt+json.dumps(dict(previous=last,observed_member_tiles=e,ordinary_train_gpu=trace)))])
write_json(r/'revised-input.json',body)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as handle: response=json.load(handle)
write_json(r/'revised-response.json',response)
s=response['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
proposal=json.loads(s)
assert all(isinstance(proposal.get(key),str) for key in ('decision','next_change','precondition','falsify'))
write_json(r/'revised-proposal.json',proposal)
