"""Strengthen a verifier bandwidth bound by forcing shared cuts for every expert on the longest stream."""
import itertools, math, runpy
from collections import defaultdict
from pathlib import Path
from spark_rsi.evolve import write_json

r=Path(__file__).parent
base=runpy.run_path(str(r.with_name('spark-code-032')/'traffic-floor.py'))
paths=base['paths'];sizes=base['sizes'];lens=base['lengths'];pos=base['positions']
longest=max(range(len(paths)),key=lens.__getitem__)
rows=[paths[longest][i] for i in sorted(paths[longest])[1:]]
assert len(rows)==69 and longest==0
widths={key:sizes[key[0]][key[1]] for key in pos}
weights=set(widths.values())
def floor(w):
    basevis={key:max(max(base['visits'](p,w) for p in by.values()),math.ceil(sum(map(len,by.values()))/w)) for key,by in pos.items()}
    core=sum(widths[k]*n for k,n in basevis.items())
    ids={key:j for j,key in enumerate(widths)}
    masks={(weight,n):sum(1<<ids[key] for key in widths if widths[key]==weight and basevis[key]==n) for weight in weights for n in (1,2)}
    bits=[sum(1<<ids[key] for key in row) for row in rows]
    cache={}
    def span(a,b):
        if (a,b) not in cache:
            x=0
            for v in bits[a:b]:x|=v
            cache[a,b]=x
        return cache[a,b]
    best=None;count=0
    # Coalescing adjacent segments of length <= w can only decrease visits. For 70 rows and w>=35,
    # four irreducible segments are impossible because the first two and last two would each exceed w.
    assert 2*(w+1)>len(rows)
    for groups in (1,2,3):
        for cut in itertools.combinations(range(1,len(rows)),groups-1):
            ends=(0,*cut,len(rows))
            lengths=[b-a for a,b in zip(ends,ends[1:])]
            if any(n>w for n in lengths) or any(a+b<=w for a,b in zip(lengths,lengths[1:])):continue
            count+=1
            seg=[span(a,b) for a,b in zip(ends,ends[1:])]+[0]*(3-groups)
            a,b,c=seg
            two=(a&b)|(a&c)|(b&c);three=a&b&c
            more=sum(weight*((masks[weight,1]&two).bit_count()+((masks[weight,1]|masks[weight,2])&three).bit_count()) for weight in weights)
            if best is None or more<best[0]:best=(more,lengths)
    old=base['floor'](w,w)
    return dict(rows=w,minimum_ms=old['min_ms']+best[0]/273e6,
                previous_ms=old['min_ms'],extra_expert_bytes=best[0],partitions=count,
                minimizing_longest_partition=best[1])
cases=[floor(w) for w in (35,36,40,44,48,56,64,70)]
write_json(r/'window-floor.json',dict(training_only=True,cases=cases,budget_ms=base['goal'],
    scope='Same assumptions as 032 traffic floor. All experts on the longest stream must share its partition. Minimize additional weighted visits over all irreducible partitions after freely dropping boundaries. Other streams receive the original per-expert lower bound; wave timing, capacity between streams, communication and compute remain optimistic.'))
print([(x['rows'],round(x['minimum_ms'],2)) for x in cases])
