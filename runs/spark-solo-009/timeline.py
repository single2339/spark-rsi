"""Capture real verify kernels on the baseline, without GPU timer instrumentation."""
import json,sqlite3,subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from build import cfg,ssh
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock,CodeController
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda f:json.loads(Path(f).read_text())
root=r/'timeline'
def capture():
    root.mkdir()
    info=read('runs/spark-solo-006/release/images.json');digest=info['worker']['binary']
    prof=read('domains/spark/patches/solo-draft-acceptance/profile.json')
    base=r/'SPLIT/phases-train'
    jobs=[dict(q,max_tokens=32) for q in read(base/'protocol.json')['requests'][:2]]
    oracle={x['name']:x['reply'][:32] for x in read(base/'profile.json')['head'] if 'reply' in x}
    write_json(root/'protocol.json',dict(jobs=jobs,binary=digest))
    with pair_lock(),CodeController(cfg,root) as ctrl:
        bench.preflight(cfg);ctrl.phase,ctrl.current='changing',None;ctrl.journal()
        for h,k in ctrl.nodes:ctrl.remote(h,k,'stop')
        for h,k in ctrl.nodes:
            ctrl.remote(h,k,'prepare',phase_profile=True,requests=jobs,profile=prof,inflight=1,binary=digest,cuda_timeline=True,native_timing=True)
        for h,k in reversed(ctrl.nodes):ctrl.remote(h,k,'start')
        def collect(node):
            host,rank=node
            status=ssh(host,'docker wait dsv41-1017-exl3-tf',timeout=360).strip()
            log=ssh(host,'docker logs dsv41-1017-exl3-tf 2>&1')
            (root/(rank+'.log')).write_text(log);assert status=='0',(rank,log[-900:])
            if rank=='head':
                rows=[json.loads(line[line.index('{'):]) for line in log.splitlines() if '"reply":' in line]
                assert len(rows)==2 and all(x['reply']==oracle[x['name']] for x in rows)
                write_json(root/'requests.json',rows)
            with (root/(rank+'.sqlite')).open('wb') as f:
                cp=subprocess.run(['ssh',host,f'cat .local/state/spark-rsi/{ctrl.token}/timeline/kernels.sqlite'],stdout=f)
                if cp.returncode:
                    f.seek(0);f.truncate()
                    subprocess.run(['ssh',host,'docker cp dsv41-1017-exl3-tf:/rsi-timeline/kernels.sqlite - | tar -xO'],stdout=f,check=True)
        with ThreadPoolExecutor(2) as pool:list(pool.map(collect,ctrl.nodes))
    hashes={k:ssh(v['host'],'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0] for k,v in info.items()}
    assert all(v['binary']==hashes[k] for k,v in info.items())
    write_json(root/'health-after.json',dict(hashes=hashes,status=bench.preflight(cfg)))
def analyze(rank):
    db=sqlite3.connect(root/(rank+'.sqlite'))
    kernels=list(db.execute('SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start'))
    gates=[x for x in kernels if x[2]=='tf_solo_gate_up']
    n=sum(x['rounds'] for x in read(root/'requests.json'))
    assert len(gates)==40*n,(rank,len(gates),n)
    # The first through the last narrow-gate kernel of each target forward:
    # omits one layer's tails, prefill and drafting; no clock alignment across devices.
    windows=[(gates[i][0],gates[i+39][1]) for i in range(0,len(gates),40)]
    totals=Counter();active=Counter();alone=Counter();i=0
    for start,end in windows:
        events=[]
        while i<len(kernels) and kernels[i][1]<=start:i+=1
        j=i
        while j<len(kernels) and kernels[j][0]<end:
            a,b,k=kernels[j];j+=1
            if b<=start:continue
            a,b=max(a,start),min(b,end)
            if b<=a:continue
            totals[k]+=b-a;events.extend(((a,1,k),(b,-1,k)))
        prev=start
        for time,delta,k in sorted(events):
            if len(active)==1:alone[next(iter(active))]+=time-prev
            active[k]+=delta
            if not active[k]:del active[k]
            prev=time
        assert not active
    top=lambda c:{k:round(v/n/1e6,4) for k,v in c.most_common(15)}
    return dict(rounds=n,gate_launches=len(gates),window_ms=sum(b-a for a,b in windows)/n/1e6,inclusive_ms=top(totals),exclusive_kernel_ms=top(alone))
if __name__=='__main__':
    if not (root/'health-after.json').exists():capture()
    write_json(root/'metrics.json',{k:analyze(k) for k in ('head','worker')})
