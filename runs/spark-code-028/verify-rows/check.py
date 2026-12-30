"""Check full causal-prefix identity at every verifier position and native commit boundary."""
from pathlib import Path
import json,sys
from spark_rsi.evolve import write_json
sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
for split in ('train','transfer'):
    ref=r.parent/split;p=read(ref/'protocol.json');requests=p['requests'];out=r/split
    truth={x['name']:x for x in read(ref/'profile.json')['head'] if 'reply' in x}
    assert len(requests)==len(truth)==4
    binary=read(r/'trace-build.json')['sha256']
    write_json(r/(split+'-protocol.json'),dict(source='028 profile',requests=requests,profile=p['profile'],binary=binary,criterion='Same request, absolute position and entire causal token prefix. Intersect the previous committed prefix separately. Compare head rows to worker; keep decisions are only made by head.'))
    if not (out/'head.log').exists():replay(cfg,p['profile'],binary,requests,out)
    def records(role):return [json.loads(l) for l in (out/(role+'.log')).read_text().splitlines() if l.startswith('{')]
    rs=records('head'); rows=[x for x in rs if 'verify_slot' in x]
    assert rows and rows==[x for x in records('worker') if 'verify_slot' in x]
    replies=[x for x in rs if 'reply' in x]
    assert len(replies)==4 and all(x['reason']=='stop' and x['reply']==truth[x['name']]['reply'] and x['token_sha']==truth[x['name']]['token_sha'] for x in replies)
    sequence={i:list(q['prompt']) for i,q in enumerate(requests)}
    gold={i:seq+truth[requests[i]['name']]['reply'] for i,seq in sequence.items()}
    committed={i:len(x) for i,x in sequence.items()}
    seen=set();positions=set();pending={};starts={};overlap=identical=rerun_committed=windows=0
    for x in rs:
        if 'verify_slot' in x:
            i=x['verify_slot'];pos=x['pos'];begin=x['begin']
            if pos==begin:
                if i in pending:
                    # The native single-stream path omits keep when every row is retained.
                    committed[i]=starts.pop(i)+len(pending.pop(i))
                assert begin==committed[i] and sequence[i][:begin]==gold[i][:begin]
                del sequence[i][begin:]; pending[i]=[]; starts[i]=begin; windows+=1
            assert pos==len(sequence[i]) and starts[i]==begin
            sequence[i].append(x['token']);pending[i].append(x['token'])
            identity=i,tuple(sequence[i])
            overlap+=int((i,pos) in positions);identical+=int(identity in seen);rerun_committed+=int(pos<committed[i])
            seen.add(identity);positions.add((i,pos))
        elif 'kept_slot' in x:
            i=x['kept_slot'];n=x['length'];assert 0<n<=len(pending.pop(i))
            committed[i]=starts.pop(i)+n
            assert committed[i]<=len(gold[i]) and sequence[i][:committed[i]]==gold[i][:committed[i]]
    for i,ids in pending.items():
        end=starts[i]+len(ids)
        assert end==len(gold[i]) and sequence[i][:end]==gold[i]
    assert set(pending)==set(starts)
    result=dict(answers_exact=4,ranks_match=True,windows=windows,target_verifier_rows=len(rows),previously_executed_positions=overlap,previously_executed_identical_causal_rows=identical,previously_committed_rows_rerun=rerun_committed)
    write_json(out/'result.json',result);print(split,result,flush=True)
