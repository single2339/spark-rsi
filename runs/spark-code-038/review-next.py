"""Audit the all-to-all idea against actual TP2 ranks and request a corrected proposal."""
import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
trace=read(r/'routes/train/routes.json')
rows=sum(sum(v['rows']) for v in trace)
nbytes=rows*5120*4
d=read(r/'development/train-0-035.json')
report=dict(status='requires revision',training_layer_rows=rows,hidden_width=5120,slots_per_row=7,
    current_tp2_postcombine_bytes_to_peer_per_rank=nbytes,
    per_slot_fp32_if_sent_before_combining_all_seven_bytes_to_peer=nbytes*7,
    current_nccl_calls=len(trace)*4,current_group_submissions=len(trace),
    possible_single_contiguous_allgather_calls=len(trace),same_network_payload_bytes=nbytes,
    conditional_receiver_scatter_local_bytes_written_per_rank=2*nbytes,
    incumbent_train_mean_full_batch_ms=read(r/'audit.json')['performance']['train']['035']['elapsed_ms'],
    source_facts=['The current expert operation combines all seven weighted outputs locally before gathering one FP32 vector per row from each TP rank. Both ranks own partial-width weights for every expert.',
                  '19 is a CUDA stream identifier. It is not a number of slots or streams. 743 ms was last first content on an earlier sample, not full elapsed.',
                  'A single packed all-to-all is not interchangeable with this allgather. Without ownership changes, missing peer partials still have to be delivered. Actual all-to-all bytes depend on which vectors are sent.'])
write_json(r/'next-review.json',report)
prior=read(r/'next-input.json');cfg=read('domains/spark/engine-config.json')
prior['messages'].extend([dict(role='assistant',content=json.dumps(read(r/'next-proposal.json'))),
    dict(role='user',content='Revise after these checks against actual source and warm measurements: '+json.dumps(report)+
         ' Consider one flat AllGather on the already contiguous packed output instead of four grouped calls. Specify rank-major order, how each request consumes its own slice on each rank and if reshaping adds local copies. More ambitious proposals are fine only with a specified correctness model. Earlier 025 eliminated just the per-request output copy and lost on the independent set. State direct controls with grade, SLO and exact mixed sampling fallback. Quantify the maximum identifiable affected work from train data without assuming all of it vanishes. A positive measured improvement can be retained. Do not claim 5x. JSON mechanism, next_probe, falsify, fivefold.')])
write_json(r/'revised-input.json',prior)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',prior,180) as resp: raw=json.load(resp)
write_json(r/'revised-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
v=json.loads(s)
assert all(isinstance(v.get(k),str) for k in ('mechanism','next_probe','falsify','fivefold'))
write_json(r/'revised-proposal.json',v)
