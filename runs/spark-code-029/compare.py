from collections import defaultdict
from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
res={}
for split in ('train','transfer'):
    stats=[]
    for arm in ('trace','candidate-trace'):
        p=r/arm/split
        qual=json.loads((p/'checked.json').read_text());assert qual['answers']==4 and qual['ranks_match']
        entries=[json.loads(l) for l in (p/'head.log').read_text().splitlines() if l.startswith('{')]
        streams=defaultdict(list);rounds=0;new=True
        for row in entries:
            if 'pick_slot' in row:new=True
            if 'input_slot' not in row:continue
            if new:rounds+=1;new=False
            streams[row['input_slot'],row['begin']].append(row['token'])
        after=sum(len(xs)-1-xs.index(1) for xs in streams.values() if 1 in xs)
        stats.append(dict(rows=qual['rows'],window_count=len(streams),rounds=rounds,after_eos=after))
    assert stats[1]['after_eos']==0 and stats[0]['after_eos']>0,(split,stats)
    res[split]=dict(parent=stats[0],candidate=stats[1])
write_json(r/'row-comparison.json',res);print(res,flush=True)
