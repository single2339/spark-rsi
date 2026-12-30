"""Score causal request-local extensions on real native verification windows. Answers are used only for scoring."""
from collections import defaultdict
from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
for split in ('train','transfer'):
    trace=r/'trace'/split
    assert read(trace/'checked.json')['ranks_match']
    records=[json.loads(l) for l in (trace/'head.log').read_text().splitlines() if l.startswith('{')]
    p=read(r/'trace'/(split+'-protocol.json'))
    prompts=[q['prompt'] for q in p['requests']]
    reply={x['name']:x['reply'] for x in records if 'reply' in x}
    full=[q+reply[row['name']] for q,row in zip(prompts,p['requests'])]
    rounds=[]; rows=[];pred=[]
    for x in records:
        if 'input_slot' in x:
            if pred:
                assert len(pred)==len(rows);rounds.append((rows,pred));rows=[];pred=[]
            rows.append(x)
        if 'pick_slot' in x:pred.append(x)
    assert rows and len(rows)==len(pred);rounds.append((rows,pred))
    out={}
    for mode in ('target_top1','prompt_plus_target'):
        edges=[{} for _ in prompts]; history=[x.copy() for x in prompts]; details=[]
        def record(slot,context,token):
            for n in range(1,min(3,len(context))+1):edges[slot][tuple(context[-n:])]=token
        if mode=='prompt_plus_target':
            for i,prompt in enumerate(prompts):
                for j in range(1,len(prompt)):record(i,prompt[:j],prompt[j])
        for idx,(inp,picks) in enumerate(rounds):
            grouped=defaultdict(list);spare=20-len(inp)
            assert spare>=0
            for x,y in zip(inp,picks):
                assert (x['input_slot'],x['begin'],x['pos'])==(y['pick_slot'],y['begin'],y['pos'])
                grouped[x['input_slot']].append((x,y))
            tails={};contexts={};ranges={};extra={i:[] for i in grouped}
            for i,items in grouped.items():
                begin=items[0][0]['begin'];tokens=[x['token'] for x,y in items]
                assert [x['pos'] for x,y in items]==list(range(begin,begin+len(tokens))) and len(history[i])>=begin
                ranges[i]=begin;contexts[i]=history[i][:begin]; tails[i]=contexts[i]+tokens
            # Spend idle rows only, one tentative row per live slot in round-robin order.
            while spare:
                before=spare
                for i in grouped:
                    if not spare or 1 in tails[i][ranges[i]:]:continue
                    seq=tails[i]
                    for n in (3,2,1):
                        key=tuple(seq[-n:])
                        if key in edges[i]:
                            t=edges[i][key];seq.append(t);extra[i].append(t);spare-=1;break
                if spare==before:break
            for i,items in grouped.items():
                begin=ranges[i];prefix=contexts[i];assert prefix==full[i][:begin]
                tokens=[x['token'] for x,y in items];end=begin+len(tokens);gain=0
                if tokens==full[i][begin:end]:
                    for a,b in zip(extra[i],full[i][end:]):
                        if a!=b:break
                        gain+=1
                # Each correct extra target-input row can advance one token unless a prior row already stops.
                terminal=1 in tokens
                details.append(dict(round=idx,slot=i,begin=begin,native=len(tokens),proposed=extra[i],matched=gain,rows_after_eos=len(tokens)-tokens.index(1)-1 if terminal else 0))
                for x,y in items:
                    prefix.append(x['token']);record(i,prefix,y['token'])
                history[i]=prefix
        out[mode]=dict(rounds=len(rounds),windows=len(details),available_rows=sum(20-len(x) for x,y in rounds),issued=sum(len(x['proposed']) for x in details),matched=sum(x['matched'] for x in details),post_eos=sum(x['rows_after_eos'] for x in details),details=details)
    write_json(r/(split+'-score.json'),out)
    print(split,{m:{k:v for k,v in d.items() if k!='details'} for m,d in out.items()},flush=True)
