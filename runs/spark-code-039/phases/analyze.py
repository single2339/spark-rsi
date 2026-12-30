"""Attribute real GPU time within named phases on each rank's own clock."""
import bisect
import collections
import json
import sqlite3
import statistics
from pathlib import Path
from spark_rsi.evolve import write_json

r = Path(__file__).parent
def read(path): return json.loads(path.read_text())
def union(intervals):
    result = []
    for a,b in sorted(intervals):
        if not result or a>result[-1][1]: result.append([a,b])
        else: result[-1][1]=max(b,result[-1][1])
    return sum(b-a for a,b in result)/1e6
def mean(values): return round(statistics.mean(values),4)

report = {}
for rank in ('head','worker'):
    with sqlite3.connect(r/'trace'/(rank+'.sqlite')) as db:
        query = 'SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start'
        rows = db.execute(query).fetchall()
        transfers=[]
        for table in ('CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET'):
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                transfers.extend(db.execute(f'SELECT start,end FROM {table}'))
        transfers.sort()
        transfer_starts=[a for a,b in transfers]
        longest_transfer=max((b-a for a,b in transfers),default=0)
    markers = [(a,b,n[4:]) for a,b,n in rows if n.startswith('rsi_')]
    phases = collections.defaultdict(list)
    opened = {}
    for a,b,name in markers:
        kind,side = name.rsplit('_',1)
        if side=='begin':
            assert kind not in opened,(rank,kind,a)
            opened[kind]=b
        else:
            assert side=='end' and kind in opened,(rank,kind)
            phases[kind].append((opened.pop(kind),a))
    assert not opened and len(phases['prefill'])==6,(rank,{k:len(v) for k,v in phases.items()})
    limits = phases.pop('batch',None)
    if rank=='head': assert limits and len(limits)==6
    if not limits:
        starts = [a for a,b in phases['prefill']]
        limits = [(a,max(y for items in phases.values() for x,y in items if a<=x<end)) for a,end in zip(starts,starts[1:]+[rows[-1][1]+1])]
    data = [(a,b,n) for a,b,n in rows if not n.startswith('rsi_')]
    starts = [a for a,b,n in data]
    longest = max(b-a for a,b,n in data)
    def contents(lo,hi):
        grouped = collections.defaultdict(list)
        for a,b,n in data[bisect.bisect_left(starts,lo-longest):bisect.bisect_left(starts,hi)]:
            if b>lo: grouped[n].append((max(a,lo),min(b,hi)))
        return grouped
    def stats(spans):
        if not spans: return dict(calls=0,elapsed=0,active=0,device_active=0,expert_exclusive=0,expert_only_device=0,top={})
        grouped = collections.defaultdict(list)
        dma=[]
        for lo,hi in spans:
            for k,v in contents(lo,hi).items(): grouped[k].extend(v)
            for a,b in transfers[bisect.bisect_left(transfer_starts,lo-longest_transfer):bisect.bisect_left(transfer_starts,hi)]:
                if b>lo: dma.append((max(a,lo),min(b,hi)))
        all_spans=[pair for v in grouped.values() for pair in v]
        other=[pair for k,v in grouped.items() if k not in ('grouped_mma_kernel','grouped_rows_kernel','grouped_cp_kernel') for pair in v]
        active=union(all_spans)
        top=sorted(((k,union(v)) for k,v in grouped.items()),key=lambda x:-x[1])[:12]
        device_active=union(all_spans+dma)
        return dict(calls=len(spans),elapsed=union(spans),active=active,device_active=device_active,
                    expert_exclusive=active-union(other),expert_only_device=device_active-union(other+dma),top=dict(top))
    batches = []
    for lo,hi in limits:
        spans={key:[(a,b) for a,b in pairs if lo<=a and b<=hi] for key,pairs in phases.items()}
        elapsed=sum(union(pairs) for pairs in spans.values())
        assert elapsed<=(hi-lo)/1e6+0.001
        batches.append(dict(phases={key:stats(pairs) for key,pairs in spans.items()},whole=stats([(lo,hi)])))
    def average(indices):
        batch=[batches[i] for i in indices]
        summary={}
        for kind in ['whole',*phases]:
            items=[b['whole'] if kind=='whole' else b['phases'][kind] for b in batch]
            summary[kind]={k:mean([x[k] for x in items]) for k in ('calls','elapsed','active','device_active','expert_exclusive','expert_only_device')}
            names=set.intersection(*(set(x['top']) for x in items))
            summary[kind]['top']=dict(sorted(((n,mean([x['top'][n] for x in items])) for n in names),key=lambda x:-x[1])[:6])
        whole=summary['whole']
        held_fixed=whole['elapsed']-whole['expert_only_device']
        summary['fixed_schedule']={
            'nonexpert_or_idle_ms':round(held_fixed,4),
            'speedup_if_expert_only_intervals_vanished':round(whole['elapsed']/held_fixed,4),
            'scope':'Descriptive within a traced batch with all other intervals held fixed. Not a hardware bound or a service speedup.'}
        return summary
    report[rank]=dict(train=average([1,2]),transfer=average([4,5]),batches=batches)
for arm in ('reference','trace'):
    batches=read(r/arm/'capture.json')['batch_ms']
    report[arm+'_host_ms']=dict(train=mean(batches[1:3]),transfer=mean(batches[4:6]),batches=batches)
write_json(r/'analysis.json',report)
