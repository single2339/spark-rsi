import json
from pathlib import Path
from spark_rsi.bench import preflight,http_json
from spark_rsi.engine_code import pair_lock
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
evidence=json.loads((r.parent/'spark-code-041/ablation-sync/result.json').read_text())['cases']['train']
lens=json.loads((r.parent/'spark-code-041/lens/result.json').read_text())['cases']['train']['4-rank32']
train=json.loads((r/'sparse/result.json').read_text())['cases']['train']
old=json.loads((r.parent/'spark-code-034/joint/train/result.json').read_text())['ranks']['head']['means']
prompt=("You are the on-box TensorFold RSI proposer. Provide one falsifiable ENGINE experiment for reducing the full target verification cost of four FIFO requests. Answer under 135 words, JSON keys mechanism, precondition, source, reject. We must retain exact tokens, quality, independent test and rollback. Training: keeping 4 of 6 routed experts in a draft predicted all 152 consecutive training tokens, but the draft's prompt alone cost 535 ms vs 356 ms whole fivefold budget. Even a free oracle draft required these measured full-target timings on TP2: "+json.dumps(old)+". Repeated expert result memoization found no identical decode inputs. Compression of packed weights failed. Already tested batched prefill/expert/attention projections, prefetch, simple overlap, oracle joint scheduling, local argmax. Propose one materially different optimization of the exact verifier. Never substitute draft logits for verification. State how a cheap measurement could reject it before building and what portion of time it could remove. Do not use or request reference answers.")
body=dict(model=cfg['model'],messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=1800,chat_template_kwargs={'thinking':False})
(r/'next-input.json').write_text(json.dumps(body,indent=2)+'\n')
with pair_lock():
 preflight(cfg)
 with http_json(cfg['endpoint']+'/v1/chat/completions',body,180) as f:ans=json.load(f)
(r/'next-response.json').write_text(json.dumps(ans,indent=2)+'\n')
txt=ans['choices'][0]['message']['content'].strip()
if txt.startswith(chr(96)*3):txt=txt.split('\n',1)[-1].rsplit(chr(96)*3,1)[0]
(r/'next-proposal.json').write_text(json.dumps(json.loads(txt),indent=2)+'\n')
