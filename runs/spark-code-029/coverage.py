"""Can a matched extension cover an entire next verifier call at the captured starts?"""
import json
from collections import defaultdict
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
out={}
for split in ('train','transfer'):
    p=json.loads((r/'trace'/(split+'-protocol.json')).read_text())
    answers={x['name']:x['reply'] for x in (json.loads(l) for l in (r/'trace'/split/'head.log').read_text().splitlines() if l.startswith('{')) if 'reply' in x}
    ends=[len(q['prompt'])+len(answers[q['name']])-1 for q in p['requests']]
    out[split]={}
    for arm,data in json.loads((r/(split+'-score.json')).read_text()).items():
        by=defaultdict(list);eligible=defaultdict(list)
        for w in data['details']:by[w['slot']].append(w)
        for slot,wins in by.items():
            for j,w in enumerate(wins[:-1]):
                n=wins[j+1];required=wins[j+2]['begin'] if j+2<len(wins) else ends[slot]
                assert n['round']==w['round']+1 and required>=n['begin']
                # Baseline emitted the pending token. The bonus correction cannot serve as input to that same forward.
                reachable=n['begin']+w['matched']
                eligible[n['round']].append(w['matched']>0 and reachable>=required)
        out[split][arm]=dict(whole_next_windows=sum(sum(flags) for flags in eligible.values()),whole_next_batches=sum(all(flags) for flags in eligible.values()),tested_next_batches=len(eligible))
write_json(r/'window-coverage.json',out)
print(out)
