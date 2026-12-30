"""Hindsight bound on any chain through all earlier top-1 or prompt bigram edges."""
from collections import defaultdict
from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
out={}
for split in ('train','transfer'):
    requests=json.loads((r/'trace'/(split+'-protocol.json')).read_text())['requests']
    trace=[json.loads(l) for l in (r/'trace'/split/'head.log').read_text().splitlines() if l.startswith('{')]
    answers={x['name']:x['reply'] for x in trace if 'reply' in x}
    full=[q['prompt']+answers[q['name']] for q in requests]
    edges=[set(zip(q['prompt'],q['prompt'][1:])) for q in requests]
    rounds=[];group=[];targets=[]
    for x in trace:
        if 'input_slot' in x:
            if targets:rounds.append((group,targets));group=[];targets=[]
            group.append(x)
        elif 'pick_slot' in x:targets.append(x)
    rounds.append((group,targets))
    future_begins=[{x['input_slot']:x['begin'] for x in xs} for xs,ys in rounds]
    result=[]
    for j,(xs,ys) in enumerate(rounds):
        assert len(xs)==len(ys);spare=20-len(xs)
        per=defaultdict(list)
        for x in xs:per[x['input_slot']].append(x)
        potential={};needed={}
        for i,rows in per.items():
            seq=full[i];begin=rows[0]['begin'];end=begin+len(rows);potential[i]=0
            if seq[begin:end]==[x['token'] for x in rows]:
                for pos in range(end,len(seq)):
                    if (seq[pos-1],seq[pos]) not in edges[i]:break
                    potential[i]+=1
            if j+1<len(rounds) and i in future_begins[j+1]:
                after=future_begins[j+2].get(i,len(seq)-1) if j+2<len(rounds) else len(seq)-1
                needed[i]=max(0,after-future_begins[j+1][i])
        # Grant each slot its perfect path and allocate idle rows with knowledge of true future.
        cover=bool(needed) and sum(needed.values())<=spare and all(potential[i]>=v for i,v in needed.items())
        result.append(dict(round=j,idle=spare,correct_extra_at_most=min(spare,sum(potential.values())),next_native_batch_coverable=cover))
        for x,y in zip(xs,ys):
            assert x['input_slot']==y['pick_slot'] and x['pos']==y['pos']
            edges[x['input_slot']].add((x['token'],y['token']))
    out[split]=dict(correct_extra_at_most=sum(x['correct_extra_at_most'] for x in result),next_native_batches_coverable=sum(x['next_native_batch_coverable'] for x in result),rounds=result)
write_json(r/'edge-bound.json',out);print({k:(v['correct_extra_at_most'],v['next_native_batches_coverable']) for k,v in out.items()})
