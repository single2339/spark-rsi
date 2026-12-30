from pathlib import Path
import json,subprocess,sys
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
from replay import replay
from package import options,make,make_cached,r
from build import build
read=lambda p:json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
def run(action,arm):
    path=r/arm/action/'result.json'
    if not path.exists():subprocess.run([sys.executable,'-u',str(r/'service.py'),action,arm],check=True)
    return read(path)
def score(rows):
    n=sum(x['usage']['completion_tokens'] for x in rows)
    spec={k:sum(x['speculative'][k] for x in rows) for k in ('rounds','accepted','drafted')}
    elapsed=sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in rows)
    return dict(tps=(n-len(rows))/elapsed,e2e=n/sum(x['e2e_s'] for x in rows),ttft=sum(x['ttft_s'] for x in rows)/len(rows),tokens=n,**spec)
def summary(m):
    return {k:m[k] for k in ('issued','hits','rate','proposed','all_rate','coverage')}
def propose(j,hist):
    file=r/f'round-{j}.json'
    if file.exists():return read(file)
    choices={k:v for k,v in options.items() if k not in hist}
    if j==4:
        choices={'CACHED':'Keep the highest-development-first-hit predictor. Preserve the same arithmetic and remove two redundant draft input uploads on eager single-stream passes. Reuse the fixed block index table and the seed already uploaded for the embedding.','FREEZE':'Stop at the best measured compromise.'}
    d=read(r/'shadow/metrics.json');hyp={k:v for k,v in d['counterfactual'].items() if k.endswith('/all')}
    msg=f"""You are the local RSI TensorFold engine source proposer. 2 GB10 TP=2, one request, fixed greedy target. Aim for 120 output token/s, improve both first-draft hit rate on genuinely submitted windows AND real post-first decode speed. Avoid gaming coverage. Paired counterfactuals at identical real prefixes: {d['rank']} are ranks of the final target in first draft distribution (9 means outside top8); first-two gap vs errors {d['gaps']}. On 620 eligible windows baseline correct=370, using mode 1/2 fewer noise keys, 4/5 larger draft contexts, 6 self-only first query, 7 omit most recent target tap, 8 full-width: {hyp}. Marginalizing/removing the latest target signal is very harmful. Prior speculative target forecasts are stale but weakly helpful in close contests: rank-limited score bonus replay {read(r/'hint-replay.json')}. Reported outside_unknown are unresolved in top8 replay. Target-side logit inspection on incorrect first tokens: {read(r/"target-audit/target-summary.json")}. These measurements do not prove a boost will work. Training HTTP speed + exact natural-output checks + separate first-hit replay from previous rounds are {hist}. Choose one from {choices}. Test a new mechanism when the previous mechanism hurt. Select a feasible source change, not a statement about the independent set. Return JSON candidate (exact option), rationale, failure_condition."""
    body=dict(model=cfg['model'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=500,chat_template_kwargs={'thinking':False})
    write_json(r/f'round-{j}-input.json',body)
    with pair_lock(),bench.http_json(cfg['endpoint']+'/v1/chat/completions',body,120) as f:resp=json.load(f)
    write_json(r/f'round-{j}-response.json',resp)
    p=json.loads(resp['choices'][0]['message']['content'].strip().strip(chr(96)).removeprefix('json').strip());assert p['candidate'] in choices
    write_json(file,p);return p
def main():
    ref=r/'solo-006/screen/result.json'
    base=dict(**score(read(ref)['rows']),first=summary(read(r/'solo-006/replay-train/metrics.json')),quality=read(ref)['match'])
    hist={'solo-006':base}
    for j in (1,2,3,4):
        p=propose(j,hist);arm=p['candidate'];d=r/arm;print(j,arm,flush=True)
        if arm=='FREEZE':break
        if not d.exists():
            if arm=='CACHED':
                best=max((k for k in hist if k!='solo-006' and hist[k]['quality']),key=lambda k:hist[k]['first']['rate'])
                make_cached(best,p['rationale'])
            else:make(arm,p['rationale'])
        if not (d/'build/head-build.json').exists():build(arm)
        result=run('screen',arm)
        assert all(read(d/'screen/execution.json').values())
        m=replay(arm,'train',ref)
        hist[arm]=dict(**score(result['rows']),first=summary(m),quality=result['match'])
        write_json(r/f'measured-{j}.json',hist[arm]);print(hist[arm],flush=True)
    arms=[k for k,v in hist.items() if k!='solo-006' and v['quality']]
    def gain(k):
        x=hist[k];return min(x['tps']/base['tps']-1,x['first']['rate']/base['first']['rate']-1)
    arm=max(arms,key=gain);write_json(r/'selection.json',dict(selected=arm,rule='maximize the smaller of the two relative development changes',history=hist))
    first=run('confirm',arm);runs=[first]
    if min(first['pairs'])<=1<=max(first['pairs']):runs.append(run('kernel-repeat',arm))
    rows=[x for d in runs for x in d['rows']];refs={}
    quality=all(d['match'] for d in runs)
    for x in rows:
        sig=[x['text'],x['usage'],x['engine']['token_sha'],x['finish_reason']]
        quality &= refs.setdefault(x['id'],sig)==sig
    scores={k:score([x for x in rows if x['arm']==k]) for k in 'AB'}
    ref=r/arm/'confirm/result.json'
    f={k:summary(replay(a,'independent',ref)) for k,a in [('A','solo-006'),('B',arm)]}
    passed=quality and f['B']['rate']>f['A']['rate'] and scores['B']['tps']>scores['A']['tps']
    write_json(r/'decision.json',dict(selected=arm,qualified=passed,quality=quality,scores=scores,first=f,pairs=[v for d in runs for v in d['pairs']],reached_120=scores['B']['tps']>=120))
if __name__=='__main__':main()
