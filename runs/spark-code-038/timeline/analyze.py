"""Measure intersections of executed GPU kernels, excluding idle stream time."""
import json
import sqlite3
from collections import Counter,defaultdict
from pathlib import Path
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(p):return json.loads(p.read_text())

def streams(path):
    db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    q='''SELECT k.deviceId,k.contextId,k.streamId,k.start,k.end,n.value
         FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON n.id=k.shortName
         ORDER BY k.start'''
    data=defaultdict(list)
    for dev,ctx,stream,a,b,n in db.execute(q):
        assert b>=a
        data[(dev,ctx,stream)].append((a,b,n))
    db.close()
    return data

def merge(rows):
    union=[]
    for a,b in sorted(rows):
        if union and a<=union[-1][1]: union[-1][1]=max(union[-1][1],b)
        else: union.append([a,b])
    return union

def intersection(a,b):
    left=right=total=0
    while left<len(a) and right<len(b):
        x,y=a[left];u,v=b[right]
        total+=max(0,min(y,v)-max(x,u))
        if y<v:left+=1
        else:right+=1
    return total

def amount(a): return sum(b-c for c,b in a)
def nccl(n): return 'nccl' in n.lower()
report={}
for rank in ('head','worker'):
    data=streams((r/'parallel'/(rank+'.sqlite')).resolve())
    layers=read(r/'parallel/capture.json')['ranks'][rank]['layers']
    # Eight native expert kernels per call; all other ops on this stream are copies and events.
    candidates=[k for k,rows in data.items() if len(rows)==8*layers and len({n for _,_,n in rows})==8]
    assert len(candidates)==1,[(k,len(v),Counter(n for _,_,n in v).most_common(3)) for k,v in data.items()]
    sid=candidates[0];side=data[sid]
    signature=[n for _,_,n in side[:8]]
    assert [n for _,_,n in side]==signature*layers
    same_device=[x for s,rows in data.items() if s!=sid and s[:2]==sid[:2] for x in rows]
    side_union=merge((a,b) for a,b,_ in side)
    overlaps={}
    for tag,predicate in [('any',lambda n:True),('nccl',nccl),('non_nccl',lambda n:not nccl(n))]:
        active=merge((a,b) for a,b,n in same_device if predicate(n))
        overlaps[tag]=intersection(side_union,active)/1e6
    parts=defaultdict(float)
    for n in {row[2] for row in same_device}:
        active=merge((a,b) for a,b,name in same_device if name==n)
        ms=intersection(side_union,active)/1e6
        if ms: parts[n]=ms
    serial=streams((r/'serial'/(rank+'.sqlite')).resolve())
    matching=[]
    for key,rows in serial.items():
        names=[n for _,_,n in rows]
        hits=[i for i,n in enumerate(names) if n==signature[0] and names[i:i+8]==signature]
        if hits: matching.append((key,rows,hits))
    assert len(matching)==1 and len(matching[0][2])==2*layers,[(k,len(h)) for k,_,h in matching]
    key,rows,hits=matching[0]
    early=[z for idx in hits[::2] for z in rows[idx:idx+8]]
    report[rank]=dict(layers=layers,sequence=signature,serial_groups=len(hits),parallel_side_stream=sid[2],
        serial_a_active_ms=sum(b-a for a,b,_ in early)/1e6,parallel_a_active_ms=amount(side_union)/1e6,
        overlapping_actual_kernel_ms=overlaps,overlap_fraction=overlaps['any']*1e6/amount(side_union),
        top_overlapping_kernels_ms=dict(sorted(parts.items(),key=lambda v:-v[1])[:8]))
write_json(r/'summary.json',report)
