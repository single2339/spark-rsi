import json,subprocess,sys
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
from build import build
from package import make,r
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
def call(*args):
    subprocess.run([sys.executable,'-u',str(r/'service.py'),*args],check=True)
def score(rows):
    n=sum(x['usage']['completion_tokens'] for x in rows)
    counts={k:sum(x['speculative'][k] for x in rows) for k in ('accepted','drafted','rounds')}
    return dict(**counts,per_round=counts['accepted']/counts['rounds'],tps=(n-len(rows))/sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in rows),e2e=n/sum(x['e2e_s'] for x in rows),ttft=sum(x['ttft_s'] for x in rows)/len(rows),tokens=n)
def wins(s,base):
    return s['per_round']>base['per_round'] and s['tps']>base['tps']
def main():
    base=score(read(r/'solo-005/screen/result.json')['rows'])
    diag=read(r/'markov/diagnosis.json')
    replay=diag['markov']
    def net(j,a):
        x=replay[f'{j}/{a}'];return x['rescued']-x['damaged']
    scales=[0.5,0.8,1.2,1.5,2.0]
    af=max(scales,key=lambda a:(net(1,a),-abs(a-1)))
    aa=max(scales,key=lambda a:(sum(net(j,a) for j in (1,2,3)),-abs(a-1)))
    specs={'FIRST':dict(alpha=af,positions='first'),'CHAIN':dict(alpha=aa,positions='all'),'MARGIN':dict(floor=0.175),'SELECTIVE':dict(floor=0.225)}
    hist={}; responses=[]
    for j in (1,2,3):
        options={k:v for k,v in specs.items() if k not in hist}
        if j==1:options={k:v for k,v in options.items() if 'alpha' in v}
        if j>1 and any(wins(x,base) for x in hist.values()):
            prior=max((k for k in hist if wins(hist[k],base)),key=lambda k:hist[k]['tps'])
            v=specs[prior]
            if not ('alpha' in v and 'floor' in v):
                specs['COMBINED']={**specs['FIRST'],**specs['MARGIN'],**v}
                options['COMBINED']=specs['COMBINED']
        msg=f"""Act as RSI TensorFold patch proposer. Optimize real batch-one greedy generation on 2 GB10s. Goal: increase accepted speculative tokens per target call and single-stream speed toward 120 token/s; output must be identical. Development baseline {base}. Verified-window first rejection counts: {diag['windows']}. Counterfactual logit + alpha * Markov bias with original prefix, alpha=1 reproduced every real selected token: {replay}. Trimmed-window one-extra-row replay by cumulative survival threshold: {read(r/'margin-replay.json')}. Measured HTTP results from preceding rounds: {hist}. Choose an untried source mutation {options}. FIRST changes only the first neural draft row. CHAIN changes all proposed rows, downstream replay conditional on original chain. MARGIN/SELECTIVE adds at most one eligible verifier row. COMBINED composes the changes when listed. Select based on measured evidence. The independent set is sealed. Return JSON with candidate (exact key), rationale, expected_tradeoff."""
        fp=r/f'round-{j}.json'
        if fp.exists():p=read(fp)
        else:
            body=dict(model=cfg['model'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=450,chat_template_kwargs={'thinking':False})
            write_json(r/f'round-{j}-input.json',body)
            with pair_lock(),bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:resp=json.load(f)
            write_json(r/f'round-{j}-response.json',resp)
            p=json.loads(resp['choices'][0]['message']['content'].strip().strip(chr(96)).removeprefix('json').strip())
            assert p['candidate'] in options,p
            write_json(fp,p)
        arm=p['candidate']; print(j,arm,options[arm],flush=True)
        d=r/arm
        if not d.exists():make(arm,options[arm],p['rationale'])
        if not (d/'build/head-build.json').exists():build(arm)
        if not (d/'screen/result.json').exists():call('screen',arm)
        trial=read(d/'screen/result.json')
        hist[arm]=dict(**score(trial['rows']),quality=trial['match'])
        if 'alpha' in options[arm]:assert all(read(d/'screen/execution.json').values())
        print(hist[arm],flush=True)
    ok=[a for a in hist if hist[a]['quality'] and wins(hist[a],base)]
    # Freeze one candidate, including a negative control if screening found no winner.
    arm=max(ok or [a for a in hist if hist[a]['quality']], key=lambda a:(hist[a]['per_round']>base['per_round'],hist[a]['tps']))
    write_json(r/'selection.json',dict(selected=arm,development_pass=arm in ok,training=hist,baseline=base))
    runs=[]
    for name in ('confirm','kernel-repeat'):
        if not (r/arm/name/'result.json').exists():call(name,arm)
        run=read(r/arm/name/'result.json');runs.append(run)
        if not min(run['pairs'])<=1<=max(run['pairs']):break
    rows=[x for run in runs for x in run['rows']]
    scores={a:score([x for x in rows if x['arm']==a]) for a in ('A','B')}
    refs={}
    quality=all(run['match'] for run in runs)
    for x in rows:
        sig=[x['text'],x['usage'],x['finish_reason'],x['engine']['token_sha']]
        quality &= refs.setdefault(x['id'],sig)==sig
    write_json(r/'decision.json',dict(selected=arm,qualified=quality and wins(scores['B'],scores['A']),quality=quality,scores=scores,pairs=[v for run in runs for v in run['pairs']],reached_120=scores['B']['tps']>=120))
if __name__=='__main__':main()
