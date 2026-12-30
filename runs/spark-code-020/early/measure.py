"""Test intermediate predictions on causal target prefixes. No held-out output goes into the proposer."""
from pathlib import Path
import json,math,statistics
from driver import replay
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
binary=read(r/'trace-build.json')['sha256']
profile={'parallel':8,'drafts':0,'graphs':0}
def measure(name,source,cuts):
    p=Path(source)
    q=read(p/'protocol.json')['requests']
    gold={x['name']:x['reply'] for x in read(p/'profile.json')['head'] if 'reply' in x}
    labels=[gold[x['name']][:n+1] for x,n in zip(q,cuts)]
    requests=[]
    for x,n in zip(q,cuts):
        assert x['prompt'].count(128822)==1 and x['prompt'][-1]==128822 and 128822 not in gold[x['name']]
        requests.append(dict(name=x['name'],prompt=x['prompt']+gold[x['name']][:n],max_tokens=1))
    assert sum(len(x['prompt']) for x in requests)<=512
    write_json(r/(name+'-protocol.json'),dict(binary=binary,profile=profile,requests=requests))
    ranks=replay(cfg,profile,binary,requests,r/name)
    def signals(rows):
        signals={}
        for row in rows:
            if 'exit_depth' in row:
                key=(row['exit_depth'],row['slot'],row['offset'])
                assert key not in signals and math.isfinite(row['margin'])
                signals[key]=(row['token'],row['margin'])
        return signals
    s=signals(ranks['head']);assert s==signals(ranks['worker'])
    scores={}
    for d in [4,8,16,24,32,36,40]:
        streams=[]
        for i,expected in enumerate(labels):
            same=[s[(d,i,t)][0]==ref for t,ref in enumerate(expected)]
            # Length of an uninterrupted correct prefix if a probe begins here on the true history.
            prefix=[]
            for start in range(len(same)):
                k=0
                while k<8 and start+k<len(same) and same[start+k]:k+=1
                prefix.append(k)
            streams.append(dict(id=q[i]['name'],correct=sum(same),count=len(same),first=same[0],
                initial_correct_up_to8=prefix[0],prefixes=prefix,correct_by_position=same))
        good=sum(x['correct'] for x in streams);n=sum(x['count'] for x in streams)
        full=[k for x in streams for k in x['prefixes'][:max(0,x['count']-7)]]
        scores[d]=dict(correct=good,n=n,streams=streams,full8_starts=len(full),full8_correct=full.count(8),
            mean_prefix8=statistics.mean(full),first_tokens_correct=sum(x['first'] for x in streams))
    assert len(s)==7*sum(map(len,labels)) and scores[40]['correct']==scores[40]['n']
    for role,rows in ranks.items():
        targets={(x['perfect_draft_stream'],x['offset']):x['token'] for x in rows if 'perfect_draft_stream' in x}
        assert targets=={(i,j):t for i,seq in enumerate(labels) for j,t in enumerate(seq)}
    write_json(r/name/'results.json',scores)
    print(name,{k:[s['correct'],s['n'],round(s['mean_prefix8'],2)] for k,s in scores.items()},flush=True)

measure('train','runs/spark-code-019/measure',[16,32,25,25])
src=Path('runs/spark-code-020/independent-baseline')
g={x['name']:x['tokens']-1 for x in read(src/'profile.json')['head'] if 'reply' in x}
measure('transfer',src,[g[x['name']] for x in read(src/'protocol.json')['requests']])
