import base64,json,struct,sys
from pathlib import Path
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('runs/spark-code-032/wide/train-protocol.json')['profile']
rows=[]
# The candidate never receives reference tokens, hashes, or answers.
source=read(r/'independent-reference-protocol.json')['requests']
for i in range(3):
    for j,q in enumerate(source):rows.append(dict(name=f'g{i}-q{j}',prompt=q['prompt'],max_tokens=1))
out=r/'capture'
if not (out/'final-health.json').exists():replay(cfg,profile,read(r/'trace-build.json')['sha256'],rows,out)
def records(role):return [json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
head,worker=map(records,('head','worker'))
def results(rows):
    return {(e['live_group'],e['stream']):[t for t, in struct.iter_unpack('<I',base64.b64decode(e['ids'],validate=True))] for e in rows if 'live_group'in e}
tokens=results(head);assert tokens==results(worker) and len(tokens)==12
gold=read(r/'independent-input.json')
timings=[]
for i in range(3):
    a,b=[next(x for x in data if x.get('live_timing')==i) for data in (head,worker)]
    for k in ['drafted','accepted','corrections','waves']:assert a[k]==b[k]
    for j in range(4):assert tokens[i,j]==gold[j]['oracle'] and tokens[i,j][-1]==1
    timings.append(dict(group=i,**{k:a[k] for k in ['drafted','accepted','corrections','waves']},**{k:max(a[k],b[k])/1e6 for k in ['total_ns','draft_ns','verify_ns']}))
assert timings[0]['accepted']==timings[1]['accepted'] and timings[2]['corrections']>0 and gold[0]['oracle'][0]!=42
for t in timings:
    for k in ['total','draft','verify']:t[k+'_ms']=t.pop(k+'_ns')
write_json(r/'result.json',dict(exact=True,original_reference_tokens_per_request=[len(q['oracle']) for q in gold],groups=timings,
  scope='Independent raw prompts only. Two normal runs, then one forced wrong first proposal. Generate blocks of at most three autoregressive top4 raw tokens. Run the untouched 40-layer/6-routed target, commit its prefix, replace the first mismatch, stop only at target EOS. Diagnostic recomputes the prompt and growing prefix for each pass. Measured time applies to this prototype.'))
