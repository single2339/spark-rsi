"""Determine how many additional true-prefix positions must be covered before a native 9/20 tail could fit."""
import base64,json,math,runpy
from collections import defaultdict
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent;d=runpy.run_path(str(r/'traffic-floor.py'))
read=d['read'];paths=d['paths'];sizes=d['sizes'];cache=d['cache'];goal=d['goal'];dense=sum(d['dense'].values())
data=read(r.with_name('spark-code-009')/'replay/profile.json')
answers=lambda rows:{x['name']:x['reply'] for x in rows if 'reply' in x}
assert answers(data['head'])==d['answers']
records=lambda rows:[x for x in rows if 'prefill_access' in x]
access=records(data['head']);assert access==records(data['worker']) and len(access)==len(sizes)==40
prefill=set()
for a in access:
    l=a['prefill_access'];mask=int.from_bytes(base64.b64decode(a['mask']),'little')
    prefill.update((l,e) for e in range(len(sizes[l])) if mask>>e&1)
assert sum(sizes[l][e] for l,e in prefill)==d['prefill']
def estimate(h):
    merged=set(prefill);positions=defaultdict(lambda:defaultdict(list));remaining=[]
    caps=[h]*len(paths) if isinstance(h,int) else h
    for stream,path in enumerate(paths):
        cap=caps[stream]
        ix=sorted(path)[1:] # same first true position free as in separate baseline
        for pos in ix[:cap]:merged.update(path[pos])
        for pos in ix[cap:]:
            for key in path[pos]:positions[key][stream].append(pos)
        remaining.append(len(ix[cap:]))
    calls=max(math.ceil(max(remaining)/9),math.ceil(sum(remaining)/20))
    expert=sum(sizes[l][e]*max(max(d['visits'](ps,9) for ps in streams.values()),math.ceil(sum(map(len,streams.values()))/20))
               for (l,e),streams in positions.items())
    merged_bytes=sum(sizes[l][e] for l,e in merged)
    byte_lower=merged_bytes+expert+(calls+1)*(dense-cache)
    return dict(oracle_prefix_cap_per_stream=h,merged_tail_positions=sum(d['lengths'])-sum(remaining),remaining_positions=remaining,
                calls=calls,merged_expert_GB=merged_bytes/1e9,target_tail_expert_GB=expert/1e9,min_ms=byte_lower/273e6,spare_ms=goal-byte_lower/273e6)
cases=[estimate(h) for h in range(max(d['lengths'])+1)]
# A conservative bound on all proposals UP TO h must allow unequal prefix sizes. Give every
# stream h rows free, but charge only the original prefill, since actual added reads can be smaller.
for c in cases:
    c['any_prefix_up_to_cap_min_ms']=c['min_ms']-(c['merged_expert_GB']*1e9-d['prefill'])/273e6
assert abs(cases[0]['min_ms']-d['cases'][0]['min_ms'])<1e-6
write_json(r/'fused-first.json',dict(assumptions='Same prompt KV/replay boundaries and exact true-prefix routes. Supply as many correct draft input rows as indicated at zero cost before target prefill. For the exact-length variant pay union of those rows and prompt expert weights; the conservative any-length variant pays no additional prompt weights. Continue with current 9-position/20-row native verifier. Perfect local lookahead. Peak bandwidth, free arithmetic and communication, retention 128 MiB per call.',first_equal_prefix_to_fit=next(c['oracle_prefix_cap_per_stream'] for c in cases if c['spare_ms']>=0),
    first_cap_not_ruled_out_any_prefix=next(c['oracle_prefix_cap_per_stream'] for c in cases if c['any_prefix_up_to_cap_min_ms']<=goal),cases=cases))
print([(c['oracle_prefix_cap_per_stream'],round(c['min_ms'],1),round(c['any_prefix_up_to_cap_min_ms'],1)) for c in cases if c['oracle_prefix_cap_per_stream'] in [0,4,8,16,24,32,48,64,70]])
