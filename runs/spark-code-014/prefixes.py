"""Observe the failing validation workload at real draft anchors without a hardware profiler."""
from pathlib import Path
import json,hashlib,subprocess,sys
from spark_rsi.engine_code import pair_lock,phase_profile
r=Path(__file__).parent
def read(p):return json.loads(p.read_text())
old=Path('runs/spark-code-011/candidate-counters')
out=r/'validation-prefixes'
def score(src,split):
    d=read(src/'profile.json')['head'];qs=read(src/'protocol.json')['requests']
    replies={x['name']:x['reply'] for x in d if 'reply' in x}
    rows=read(r/'api'/split/'1-candidate.json')['rows']
    assert len(rows)==len(replies)==4
    for row in rows:
        ids=replies[row['id']]
        sha=hashlib.sha256(','.join(map(str,ids)).encode()).hexdigest()[:12]
        assert (len(ids),sha)==(row['usage']['completion_tokens'],row['engine']['token_sha'])
    samples={x['name']:[] for x in qs}
    for x in d:
        if 'draft_slot' not in x:continue
        q=qs[x['draft_slot']];seq=q['prompt']+replies[q['name']];a=x['q0'];pred=x['draft']
        assert seq[a]==x['id']
        available=seq[a+1:a+1+len(pred)]
        n=0
        for want,got in zip(available,pred):
            if want!=got:break
            n+=1
        samples[q['name']].append(dict(emitted=a-len(q['prompt'])+1,proposed=len(pred),comparable=len(available),correct_prefix=n))
    return samples
if __name__=='__main__':
    try:
        with pair_lock():phase_profile(read(Path('domains/spark/engine-config.json')),read(r/'workloads.json')['validation'],read(r/'profile.json'),out,read(old/'trace-build.json')['sha256'],expert_markers=False)
    finally:
        if (out/'engine-transaction.json').exists():
            subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-014/validation-prefixes'],check=True)
    ans={'train':score(old/'measure','train'),'validation':score(out,'validation')}
    (r/'prefix-quality.json').write_text(json.dumps(ans,indent=2)+'\n')
    for split,name in [('train','engine-train-sequence'),('validation','v14-ints')]:
        print(split,[(x['proposed'],x['correct_prefix']) for x in ans[split][name]])
