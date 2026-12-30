"""Compare full generation with padded, synchronized, exact and pre-recorded expert launch dimensions."""
import base64,json,os,sys,subprocess,struct
from pathlib import Path
from statistics import median
from concurrent.futures import ThreadPoolExecutor
from spark_rsi.engine_code import CodeController,ssh,pair_lock
from spark_rsi.bench import preflight
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')

def replay(out,binary,requests):
    if (out/'final-health.json').exists():return
    out.mkdir()
    try:
        with pair_lock(),CodeController(cfg,out) as ctrl:
            preflight(cfg)
            ctrl.phase,ctrl.current='changing',None;ctrl.journal()
            for h,role in ctrl.nodes:ctrl.remote(h,role,'stop')
            for h,role in ctrl.nodes:ctrl.remote(h,role,'prepare',phase_profile=True,requests=requests,profile=profile,inflight=4,binary=binary,native_timing=True)
            for h,role in reversed(ctrl.nodes):ctrl.remote(h,role,'start')
            def collect(node):
                h,role=node
                rc=ssh(h,'docker wait dsv41-1017-exl3-tf',timeout=300).strip()
                log=ssh(h,'docker logs dsv41-1017-exl3-tf 2>&1');(out/(role+'.log')).write_text(log)
                assert rc=='0',(role,log[-1100:])
            with ThreadPoolExecutor(2) as pool:list(pool.map(collect,ctrl.nodes))
    finally:
        if (out/'engine-transaction.json').exists():subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
schedule=read(r/'schedule.json')
cases={'train':read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4],
       'retired034':read('runs/spark-code-034/independent-input.json'),
       'retired039':read('runs/spark-code-040/independent-input.json')}
results={}
for case,qs in cases.items():
    req=[dict(name=f'g{g}-q{j}',prompt=q['prompt'],max_tokens=q['max_tokens']) for g in range(len(schedule)) for j,q in enumerate(qs)]
    out=r/case
    replay(out,read(r/'trace-build.json')['sha256'],req)
    # Some native executables prefix their messages on stderr with other records; parse that individual line as needed.
    def keyed(role,key):
        return [json.loads(l[l.index('{'):]) for l in (out/(role+'.log')).read_text().splitlines() if '"'+key+'":' in l]
    for key in ('tile_group','tile_layer','sized_layers'):
        assert keyed('head',key)==keyed('worker',key),key
    assert [(v['tile_group'],v['arm']) for v in keyed('head','tile_group')]==list(enumerate(schedule))
    sizes=keyed('head','tile_layer');assert [v['tile_layer'] for v in sizes]==list(range(40))
    assert [v['sized_layers'] for v in keyed('head','sized_layers')]==[40]*len(schedule)
    replies=keyed('head','reply')
    gold={q['name']:qs[i%4]['oracle'] for i,q in enumerate(req)}
    assert len(replies)==len(req) and all(x['reason']=='stop' for x in replies) and {x['name']:x['reply'] for x in replies}==gold
    finished=keyed('head','rsi_batch_finished')
    assert [x['rsi_batch_finished'] for x in finished]==list(range(1,len(schedule)+1))
    ms={arm:[x['elapsed_ms'] for j,x in enumerate(finished) if j>=5 and schedule[j]==arm] for arm in range(4)}
    assert all(len(v)==4 for v in ms.values())
    padded=sum(v['gate_full']*36+v['down_full']*40 for v in sizes)
    live=sum(v['gate_live']*36+v['down_live']*40 for v in sizes)
    results[case]=dict(full_answers=len(replies),regular_ctas=padded,live_ctas=live,
        median_ms={str(arm):median(a) for arm,a in ms.items()},times_ms=ms,
        paired_mean_speedup={str(arm):sum(x/y-1 for x,y in zip(ms[0],ms[arm],strict=True))/len(ms[0]) for arm in range(1,4)})
    write_json(out/'summary.json',results[case])
write_json(r/'result.json',dict(arms={'0':'padded','1':'synchronize and read counts; padded','2':'synchronize and read counts; exact','3':'exact sizes supplied free from capture'},cases=results,
 scope='One live capture per case; four warm-up arms followed by four balanced timing blocks. All jobs generated to natural EOS on both ranks. Capture replay is a diagnostic only.'))
