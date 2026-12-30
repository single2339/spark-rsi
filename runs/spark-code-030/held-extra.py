"""See if one more *already generated* native token can use idle verifier capacity."""
from collections import defaultdict
from pathlib import Path
import json
from spark_rsi.evolve import write_json
root=Path(__file__).parent
prev=root.with_name('spark-code-029')/'trace'
read=lambda p:json.loads(p.read_text())
summary={}
for split in ('train','transfer'):
    log=[json.loads(l) for l in (prev/split/'head.log').read_text().splitlines() if l.startswith('{')]
    protocol=read(prev/(split+'-protocol.json'))
    answers={x['name']:x['reply'] for x in log if 'reply' in x}
    gold=[q['prompt']+answers[q['name']] for q in protocol['requests']]
    epoch=[];held=defaultdict(list);waves=[]
    def close():
        if not epoch:return
        groups=defaultdict(list)
        for row in epoch:groups[row['input_slot'],row['begin']].append(row['token'])
        candidates=[];unseen=0;extra_full=0
        for (slot,start),tokens in groups.items():
            if 1 in tokens:continue
            draft=held.get((slot,start),[])
            if draft[:len(tokens)-1]!=tokens[1:]:
                unseen+=1;continue
            if len(draft)>len(tokens)-1:
                token=draft[len(tokens)-1]
                ok=gold[slot][start:start+len(tokens)+1]==tokens+[token]
                if len(epoch)<20:candidates.append(dict(slot=slot,token=token,matched=ok))
                else:extra_full+=1
        waves.append(dict(rows=len(epoch),available=20-len(epoch),already_held=candidates,unobserved=unseen,held_but_would_displace=extra_full))
        epoch.clear()
    for x in log:
        if 'draft_slot' in x:
            k=x['draft_slot'],x['begin']
            assert len(held[k])==x['j'];held[k].append(x['token'])
        if 'input_slot' in x:epoch.append(x)
        if 'pick_slot' in x:close()
    close()
    assert len(waves)==read(root.with_name('spark-code-029')/'row-comparison.json')[split]['parent']['rounds']
    summary[split]=dict(waves=waves,rounds=len(waves),idle_rows=sum(x['available'] for x in waves),
        waves_with_already_held_extra=sum(bool(x['already_held']) for x in waves),
        waves_with_correct_already_held_extra=sum(any(c['matched'] for c in x['already_held']) for x in waves),
        unobserved_nonterminal_windows=sum(x['unobserved'] for x in waves))
write_json(root/'held-extra.json',summary)
for k,v in summary.items():print(k,{k:v for k,v in v.items() if k!='waves'})
