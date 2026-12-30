"""Propose the next experiment using only training/validation results and source facts."""
from pathlib import Path
import json
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
evidence={}
for split in ('train','validation'):
    f=r/'api'/split/'decision.json'
    if f.exists(): evidence[split]=read(f)['relative_gains']
evidence['fp32_train']=read(r/'train/result.json')['ranks']
evidence['phase_train']={role:read('runs/spark-code-024/warm/train/result.json')[role]['exclusive_ms'] for role in ('head','worker')}
dispatch=[json.loads(line) for line in (r/'api/dispatch.jsonl').read_text().splitlines()]
marks=[json.loads(line) for line in (r/'api/kernel-dispatch.jsonl').read_text().splitlines()]
assert len(dispatch)==len(marks)
for split in ('train','validation'):
    records=[]
    ids={row['id'] for row in read(r/'workloads.json')[split]}
    numbers={'baseline':0,'candidate':0}
    for call,mark in zip(dispatch,marks):
        if set(call['ids'])!=ids:continue
        arm='candidate' if len(mark['ranks']['head'])==2 else 'baseline'
        sample=read(r/'api'/split/f'{numbers[arm]}-{arm}.json')
        numbers[arm]+=1
        records.append(dict(arm=arm,merged=call['groups']['head'],burst_ms=round(1000*sample['metrics']['elapsed_s'],2),max_engine_ms=round(1000*max(x['engine']['seconds'] for x in sample['rows']),2)))
    evidence[split+'_batches']=records
clock=read(r/'clock/train/result.json')
evidence['full_train_clock']={k:v for k,v in clock.items() if k!='ranks'}
evidence['full_train_clock']['head_means']={'native_023':clock['ranks']['head']['means']['0'],'routed_16':clock['ranks']['head']['means']['16']}
evidence['previous_gate_up']={split:read('runs/spark-code-027/api/'+split+'/decision.json')['relative_gains'] for split in ('train','validation')}
prompts=[q['prompt'] for q in read(r/'train/protocol.json')['requests']]
prefixes={tuple(tokens[:n]) for tokens in prompts for n in range(1,len(tokens)+1)}
evidence['same_batch_exact_prompt_prefixes']=dict(total_rows=sum(map(len,prompts)),unique_prefix_rows=len(prefixes),inputs='training only')
query="""You propose the next change to TensorFold serving DeepSeek V4.1 Flash on two GB10 ranks. Use only the attached training and validation data. Four FIFO requests, unchanged weights and greedy full natural answers, baseline token hashes, quality/speed gates, and failure rollback are fixed. The external objective is fivefold original whole-burst goodput. The full_train_clock measured down refers ONLY to expert down in grouped PREFILL. Full-engine time includes all naturally finished decode. Decode MoE on this checkpoint was already close to pure scanning at 242 GB/s. A prior exact gate/up port saved about 55ms of prefill but failed HTTP validation. The new exact prefill down kernel has been timed both as an actual complete batch and at API boundaries. Evaluate numerical scope before recommending another kernel. A perfect draft alone was previously insufficient. An earlier model response mislabeled arm 16 as a rank: the real rank names are head and worker. You MUST exit the prefill down-only branch: even completely eliminating it was measured to give at most 1.070x on train. The two TP ranks own DIFFERENT slices. Weight-tile equality never proves output equality when inputs differ. Consider the substantially larger post-prefill decode interval or an end-to-end redesign. The deployed greedy verifier has per-slot positional KV rollback and commits accepted positions, so do not suggest caching already-committed rows without a trace proving they were rerun. Give only one falsifiable change, at most 65 words per field. Select only one feasible exact engine experiment aimed at removing repeated computation or weight traffic across the major stages or at a different actual hot path. Avoid reiterating small tile sweeps, common cached benchmark answers, sparse guesses, unverified future knowledge, shrinking responses or changing quality. Models may form hypotheses but must measure both incidence and achievable upper bound before modifying serving. Existing code has a 20-row packed verifier, native DSpark drafter and both TP ranks own quantized expert slices. Require a diagnostic using stored training traces or minimally instrumented native code, then a compiled patch if justified. Describe precise cache invalidation or synchronization dependencies if any. Return JSON target, change, hypothesis, measurement, ceiling, reject_if. Distinguish upper bound and throughput. If no evidence supports a fivefold candidate, say so and propose a falsifiable next step without claiming a speedup."""
payload=dict(model=cfg['model'],temperature=0,max_tokens=1800,chat_template_kwargs=dict(thinking=False),messages=[dict(role='user',content=query+'\n'+json.dumps(evidence))])
write_json(r/'next-input.json',payload)
with pair_lock():
    preflight(cfg)
    with http_json(cfg['endpoint']+'/v1/chat/completions',payload,180) as res:raw=json.load(res)
write_json(r/'next-response.json',raw)
s=raw['choices'][0]['message']['content'].strip()
if s.startswith(chr(96)*3):s=s.split('\n',1)[1].rsplit(chr(96)*3,1)[0]
obj=json.loads(s);assert all(k in obj for k in ('target','change','hypothesis','measurement','ceiling','reject_if'))
write_json(r/'next-proposal.json',obj)
