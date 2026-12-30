"""Fixed actual 20-row dispatch budget, including the pending target row of every live stream."""
from itertools import groupby
import json,re,sys
from pathlib import Path
from spark_rsi.evolve import write_json
from spark_rsi.draft_audit import window_gain
r=Path(__file__).parent
sys.path.insert(0,str(r.parent))
from evaluate import read,gains,score,prefix
source=Path('runs/spark-code-001/upstream/zig/src/families/dsv41/draft.zig').read_text()
ms=[float(x) for x in re.search(r'const round_ms = \[_\]f64\{([^}]+)',source).group(1).split(',')]

def analyze(name):
    out=r/name
    d=read(out/'profile.json')['head']
    exp=read(out/'protocol.json')
    cap=exp['profile']['round_rows']
    tasks=exp['requests']
    ref={x['name']:x['reply'] for x in d if 'reply' in x}
    actual=[list(g) for yes,g in groupby((x for x in d if 'verified_slot' in x or 'branch_slot' in x),lambda x:'verified_slot' in x) if yes]
    all_paths={}
    for x in d:
        if 'branch_slot' in x:all_paths.setdefault((x['branch_slot'],x['q0']),[]).append(x['alternate'])
    totals=next(x for x in d if 'shared_rounds' in x)
    assert len(actual)==totals['steps'] and sum(len(group)>1 for group in actual)==totals['shared_rounds']
    examples={(v['slot'],v['q0']):v for v in read(out/'branches.json')}
    field,cut,depth=read(r/'train/result.json')['policy']
    logs=[]
    for group in actual:
        base=sum(len(x['ids']) for x in group);free=cap-base
        perfect_gain=0;unrestricted_gain=0
        assert 0<=free<cap
        wants=[];possible=[(0,0)];ordinary=0
        for x in group:
            s,q,ids=x['verified_slot'],x['q0'],x['ids']
            task=tasks[s];seq=task['prompt']+ref[task['name']];assert ids[0]==seq[q]
            gold=seq[q+1:]
            count,upper,perfect=window_gain(ids[1:],all_paths.get((s,q),()),gold)
            ordinary+=count
            unrestricted_gain+=upper
            perfect_gain+=perfect
            if len(ids)==1:continue
            v=examples[s,q]
            if not v['forks']:continue
            f=min(v['forks'],key=lambda f:(f[field],f['j']))
            if f[field]<=cut:wants.append((f[field],s,f,v))
            options={(0,0)}
            for fork in v['forks']:
                for n in range(1,min(free,len(fork['alternate'])-fork['j'])+1):
                    _,bonus,cost=gains(v,fork,n)
                    options.add((cost,bonus))
            possible=list({(a+c,b+d) for a,b in possible for c,d in options if a+c<=free})
        used=bonus=0
        for _,s,f,v in sorted(wants,key=lambda row:row[:2]):
            n=min(depth,free-used)
            if n<1:continue
            _,k,c=gains(v,f,n);bonus+=k;used+=c
        best=max(possible,key=lambda t:(t[1],-t[0]))
        logs.append(dict(perfect_width_committed_upper=perfect_gain,all_native_alternates_committed_upper=unrestricted_gain,base_rows=base,ordinary_committed=ordinary,free_rows=free,added_rows=used,
             extra_committed=bonus,oracle_extra_committed=best[1],oracle_rows=best[0],
             nominal_linear_table_added_ms=ms[base+used-1]-ms[base-1]))
    assert sum(x['ordinary_committed'] for x in logs)==totals['tokens']-len(ref)
    summary={k:sum(x[k] for x in logs) for k in logs[0]}
    write_json(out/'row-budget.json',dict(actual_cap=cap,rounds=logs,summary=summary))
    print(name,summary,flush=True)
if __name__=='__main__':
    for n in sys.argv[1:] or ['train','research','independent','transfer']:analyze(n)
