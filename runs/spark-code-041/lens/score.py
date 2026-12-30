"""Test prefix length, not isolated next-token hits. Never use transfer answers to fit or select a draft."""
import base64,json,runpy,struct
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
assert read(r/'evaluate/checked.json')['batches']==6 and read(r/'capture/checked.json')['batches']==10
import sys
readout=Path(sys.argv[1]) if len(sys.argv)>1 else r/'evaluate'
assert read(readout/'checked.json')['batches']==6
sets=read(r/'workloads.json')[4:]
labels=['target']+[f'{depth}-{family}' for depth in (2,4,8,32) for family in ('raw','diagonal','rank32')]
def scores(role):
    out={}
    for line in (readout/f'{role}.log').read_text().splitlines():
        if not line.startswith('{"lens_arm"'):continue
        v=json.loads(line);k=(v['batch'],v['slot'],labels[v['lens_arm']]);assert k not in out
        out[k]=[t for t, in struct.iter_unpack('<I',base64.b64decode(v['tokens'],validate=True))]
    assert len(out)==6*4*13
    return out
pred=scores('head');assert pred==scores('worker')
names=['train','independent034','independent039']
originals=[read(p)['ranks']['head']['masks'] for p in ('runs/spark-code-034/joint/train/result.json','runs/spark-code-034/joint/independent/result.json','runs/spark-code-040/joint/independent/result.json')]
rows=[json.loads(l) for l in Path('runs/spark-code-040/prefix/capture/head.log').read_text().splitlines() if l.startswith('{')]
picks={(v['prefix_group']//2,v['layer'],v['request']):list(struct.iter_unpack('<7i',base64.b64decode(v['picks']))) for v in rows if 'prefix_group' in v}
sizes=runpy.run_path('runs/spark-code-030/expert-budget.py')['sizes']
bounds=read('runs/spark-code-040/prefix/frontier.json')['cases']
def byte_estimate(i,ks):
    total=0
    for li in range(40):
        prompt=originals[i][str(li)][0];tail=0
        for j,k in enumerate(ks):
            for n,ids in enumerate(picks[i,li,j]):
                b=sum(1<<e for e in ids)
                if n<k:prompt|=b
                else:tail|=b
        for roles in (prompt,tail):total+=sum(v for e,v in enumerate(sizes[li]) if roles>>e&1)
    waves=1+int(any(k<len(q['gold'])-1 for k,q in zip(ks,sets[i],strict=True)))
    total+=1946746880*waves
    return dict(optimistic_bytes=total,peak_ms_with_cache=(total-(128<<20)*waves)/273e6)
result={}
for i,name in enumerate(names):
    dataset=sets[i];arms={}
    for arm in labels:
        prefix=[];agreement=hits=first=continuations=total=0
        for j,q in enumerate(dataset):
            want=q['gold'];y=pred[i,j,arm];alone=pred[i+3,j,arm]
            assert len(want)==len(y) and len(alone)==1 and want[-1]==1
            if arm=='target':assert y==want and alone[0]==want[0]
            n=next((k for k,(x,z) in enumerate(zip(y,want,strict=True)) if x!=z),len(want))
            prefix.append(min(n,len(want)-1) if alone[0]==want[0] else 0)
            hits+=sum(x==z for x,z in zip(y,want,strict=True));total+=len(want)
            first+=alone[0]==want[0];agreement+=alone[0]==y[0];continuations+=y==want and alone[0]==want[0]
        arms[arm]=dict(positions=total,correct_positions=hits,prompt_only_first_correct=first,prompt_only_and_teacher_first_agree=agreement,
                       full_correct_including_eos=continuations,accepted_non_eos_prefix=prefix,total_accepted=sum(prefix),**byte_estimate(i,prefix))
    assert arms['target']['optimistic_bytes']==bounds[name]['uniform'][str(max(bounds[name]['lengths']))]['total_bytes']
    result[name]=arms
eligible=[f'{depth}-{family}' for depth in (2,4) for family in ('diagonal','rank32')]
winner=max(eligible,key=lambda arm:result['train'][arm]['total_accepted'])
write_json(r/'result.json',dict(training_selected=winner,scope='Frozen greedy target head on true shallow states. Teacher-forced subsequent positions count only up to first error, and a wrong actual prompt-only first prediction sets prefix to zero. Projection input for the target itself must reproduce all ordinary answers. Byte estimate grants the proposed prefix for free; all remaining correct tokens verified in one wave.',cases=result))
