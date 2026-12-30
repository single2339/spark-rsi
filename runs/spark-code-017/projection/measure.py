"""Counterfactual full-answer verification on retired validation. Never use for candidate selection or throughput."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import subprocess
import sys

from spark_rsi.bench import benchmark
from spark_rsi.engine_code import CodeController, pair_lock, ssh
from spark_rsi.evolve import write_json

r = Path(__file__).parent
old = Path('runs/spark-code-014/validation-prefixes')
def read(p):
    return json.loads(Path(p).read_text())

cfg = read('domains/spark/engine-config.json')
profile = dict(parallel=8, drafts=0, graphs=0)
reference = {row['name']:row['reply'] for row in read(old/'profile.json')['head'] if 'reply' in row}
protocol = read(old/'protocol.json')['requests']
reference_rows = {x['id']:x for x in read('runs/spark-code-014/api/validation/0-baseline.json')['rows']}
requests = []
for row in protocol:
    ids = row['prompt']
    reply = reference[row['name']]
    assert ids[-1] == 128822 and ids.count(128822) == 1 and 128822 not in reply and reply[-1] == 1
    requests.append(dict(name=row['name'], prompt=ids+reply[:-1], max_tokens=1))
assert len(requests) == 4 and sum(len(x['prompt']) for x in requests) <= 512
tasks = read('runs/spark-code-014/workloads.json')['validation']
original = read('runs/spark-code-003/build/builds.json')['original']
binary = read(r/'trace-build.json')['sha256']
def verify_restore(out):
    subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-017/projection/'+out.name],check=True)

out = Path('runs/spark-code-016/original')
if not (out/'final-health.json').exists():
    out.mkdir(exist_ok=False)
    try:
        with pair_lock(), CodeController(cfg,out) as ctrl:
            assert ctrl.baseline == dict(parallel=8, drafts=1, graphs=1)
            for host,role in ctrl.nodes:
                assert ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0] == original[role]
            for i in range(5):
                s = benchmark(cfg,tasks,cfg['engine_client_policy'])
                write_json(out/f'{i}.json',s)
                assert not s['faults'] and s['metrics']['quality_pass_rate']==s['metrics']['slo_pass_rate']==1
                for row in s['rows']:
                    ref=reference_rows[row['id']]
                    assert (row['engine']['token_sha'],row['text'],row['usage'],row['finish_reason']) == (ref['engine']['token_sha'],ref['text'],ref['usage'],ref['finish_reason'])
    finally:
        verify_restore(out)
elapsed = statistics.median(read(out/f'{i}.json')['metrics']['elapsed_s'] for i in range(5))
# Each process first executes the identical group on fresh lanes to warm kernels and data.
driver_requests = [dict(q,name=f"{batch}-{q['name']}") for batch in ('warm','measure','phases') for q in requests]
times = []
for i in range(1):
    out = r/f'replay-{i}'
    out.mkdir(exist_ok=False)
    write_json(out/'protocol.json',dict(binary=binary, profile=profile,requests=driver_requests))
    try:
        with pair_lock(), CodeController(cfg,out) as ctrl:
            ctrl.phase,ctrl.current='changing',None
            ctrl.journal()
            for host,role in ctrl.nodes:
                ctrl.remote(host,role,'stop')
            for host,role in ctrl.nodes:
                ctrl.remote(host,role,'prepare',phase_profile=True,requests=driver_requests,profile=profile,
                            inflight=4,binary=binary,nsight_compute=False)
            for host,role in reversed(ctrl.nodes):
                ctrl.remote(host,role,'start')
            def collect(node):
                host,role=node
                status=ssh(host,'docker wait dsv41-1017-exl3-tf',timeout=240).strip()
                log=ssh(host,'docker logs dsv41-1017-exl3-tf 2>&1')
                (out/f'{role}.log').write_text(log)
                assert status=='0',role
                return role,[json.loads(l) for l in log.splitlines() if l.startswith('{')]
            with ThreadPoolExecutor(2) as pool:
                ranks=dict(pool.map(collect,ctrl.nodes))
    finally:
        verify_restore(out)
    obs={}
    for role,log in ranks.items():
        markers=[l for l in log if 'perfect_draft_backbone_ns' in l]
        assert len(markers)==3 and all(m['streams']==4 and m['rows']==sum(len(x['prompt']) for x in requests) for m in markers)
        predictions=[]
        for j,req in enumerate(requests):
            rows=[l for l in log if l.get('perfect_draft_stream')==j]
            expected=reference[req['name']]
            assert [l['offset'] for l in rows]==list(range(len(expected)))*3
            rows=rows[len(expected):2*len(expected)]
            predictions.append(dict(id=req['name'],positions=len(expected),different=sum(l['token']!=token for l,token in zip(rows,expected))))
        phases=[x['full_answer_expert_ms'] for x in log if 'full_answer_expert_ms' in x]
        assert len(phases)==1 and phases[0]>0
        obs[role]=dict(experts_s=phases[0]/1000,phase_run_s=markers[2]['perfect_draft_backbone_ns']/1e9,backbone_s=markers[1]['perfect_draft_backbone_ns']/1e9,warmup_s=markers[0]['perfect_draft_backbone_ns']/1e9,predictions=predictions)
        kernel=[l for l in log if 'wo_a_layer' in l]
        assert len(kernel)>0 and all(l['ms']>0 and l['words']>0 and l['nonfinite']==0 for l in kernel)
        assert all(l['different']==0 for l in kernel if not l['alt'])
        by={}
        for l in kernel:
            by.setdefault((l['wo_a_layer'],l['n']),[]).append(l)
        assert all(sorted((l['alt'],l['rep']) for l in parts)==sorted((bool(i in (1,2)) if key[0]%2==0 else bool(i in (0,3)),i) for i in range(4)) for key,parts in by.items())
        obs[role]['wo_a']={arm:dict(ms=sum(l['ms'] for l in kernel if l['alt']==alt)/2,different=sum(l['different'] for l in kernel if l['alt']==alt),words=sum(l['words'] for l in kernel if l['alt']==alt),calls=sum(1 for l in kernel if l['alt']==alt)) for arm,alt in [('parent',False),('candidate',True)]}
        layers=[l for l in log if 'group_layer' in l]
        assert [x['group_layer'] for x in layers]==list(range(42))
        obs[role]['ms']={k:sum(x['ms'][k] for x in layers) for k in layers[0]['ms']}
        assert sum(x['different'] for x in predictions)==0
    assert obs['head']['predictions']==obs['worker']['predictions']
    write_json(out/'result.json',obs)
    times.append(obs)
write_json(r/'results.json',dict(original_elapsed_s=elapsed,fivefold_s=elapsed/5,replays=times,rows=sum(len(x['prompt']) for x in requests)))
