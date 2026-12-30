"""Run the frozen arms and keep the original-process rollback contract."""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from spark_rsi import bench, engine_code as code
from spark_rsi.evolve import gate,write_json

r=Path(__file__).parent
def read(p): return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
tasks=read(r/'workloads.json')
protocol=read(r/'protocol.json')
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
parent=read(r.with_name('spark-code-035')/'build/builds.json')
arms={'035':parent['candidate'],'original':parent['original']}
for arm in ('stride','copy'):
    manifest=read(r/f'build-{arm}/builds.json')
    assert manifest['original']==arms['original']
    assert hashlib.sha256((r/arm/'candidate.patch').read_bytes()).hexdigest()==manifest['patch_sha256']
    arms[arm]=manifest['candidate']
write_json(r/'arm-hashes.json',arms)

def signatures(rows):
    return {x['id']:(x['text'],x['engine']['token_sha'],x['finish_reason'],x['usage'],x['ok']) for x in rows}

def wave(jobs):
    barrier=threading.Barrier(len(jobs)); t=time.monotonic()
    def request(job):
        barrier.wait(timeout=12)
        return bench.request_task(cfg,job,t)
    with ThreadPoolExecutor(len(jobs)) as pool: rows=list(pool.map(request,jobs))
    assert all(x.get('finish_reason')=='stop' and x.get('ok') and x.get('engine',{}).get('token_sha') for x in rows),rows
    return rows

def mixed():
    original=bench.http_json
    temps={j['prompt']:t for j,t in zip(tasks['regression'],[0,.5,0,.5],strict=True)}
    def sampled(url,body=None,timeout=60):
        if body and body.get('messages') and body.get('stream'):
            body={**body,'temperature':temps[body['messages'][0]['content']],'seed':167}
        return original(url,body,timeout)
    bench.http_json=sampled
    try: return wave(tasks['regression'])
    finally: bench.http_json=original

def score(out, split, other, candidate):
    def collect(arm): return [read(out/f'{split}-{i}-{arm}.json') for i in range(4)]
    base,test=collect(other),collect(candidate)
    result=gate(base,test,0,require_token_sha=True,use_mean_gain=True)
    pairs=[(signatures(a['rows']),signatures(b['rows'])) for a,b in zip(base,test,strict=True)]
    mismatches=[(i,k) for i,(a,b) in enumerate(pairs) for k in a if a[k]!=b[k]]
    if mismatches:result.update(accept=False,reason='Full response signature changed')
    result['mismatches']=mismatches
    result['rps']={arm:16/sum(s['metrics']['elapsed_s'] for s in samples) for arm,samples in [(other,base),(candidate,test)]}
    return result

def run(name,splits,order):
    out=r/name
    out.mkdir()
    write_json(out/'protocol.json',dict(order=order,splits=splits,arms=arms))
    try:
        with code.pair_lock():
            bench.preflight(cfg)
            with code.CodeController(cfg,out) as ctrl:
                for i,labels in enumerate(order):
                    for arm in labels:
                        print(name, i+1, arm,flush=True)
                        settings=ctrl.baseline if arm=='original' else profile
                        ctrl.switch(settings,'original' if arm=='original' else arms[arm])
                        for host,role in ctrl.nodes:
                            assert code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==arms[arm][role]
                        write_json(out/f'primer-{i}-{arm}.json',wave(read(r/'primer.json')))
                        if name=='development' and i==0:
                            grouped=code.grouped_dispatch(ctrl.nodes)
                            rows=mixed()
                            after=code.grouped_dispatch(ctrl.nodes)
                            diff={k:after[k][len(grouped[k]):] for k in grouped}
                            write_json(out/f'mixed-{arm}.json',dict(rows=rows,groups=diff))
                            assert diff['head']==diff['worker'] and [x['group_prefill'] for x in diff['head']]==[4], diff
                            regression=wave(tasks['regression'])
                            write_json(out/f'regression-{arm}.json',regression)
                        for split in splits:
                            def flat_records():
                                if arm not in ('copy','stride'): return {}
                                result={}
                                for host,role in ctrl.nodes:
                                    marker='{"rsi_flat":'
                                    lines=code.ssh(host,"docker logs dsv41-1017-exl3-tf 2>&1 | grep rsi_flat || true").splitlines()
                                    result[role]=[json.loads(line[line.index(marker):]) for line in lines if marker in line]
                                return result
                            before=flat_records()
                            result=code.measure_grouped(cfg,tasks[split],cfg['engine_client_policy'],ctrl,out)
                            if before:
                                current=flat_records()
                                result['flat_dispatch']={k:current[k][len(before[k]):] for k in before}
                                observed=result['flat_dispatch']
                                assert observed['head']==observed['worker'] and all(x['rsi_flat']==arm and x['layers']==40 for x in observed['head'])
                                assert [x['group'] for x in observed['head']]==[x['requests'] for x in result['prefill_groups']]
                            write_json(out/f'{split}-{i}-{arm}.json',result)
                            assert not result['faults'] and all(x['ok'] for x in result['rows']),result['faults']
    finally:
        if (out/'engine-transaction.json').exists():
            subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
    decisions={}
    pairs=[('035','stride'),('035','copy'),('copy','stride')]
    if 'test' in splits: pairs.extend([('original','stride'),('original','copy'),('original','035')])
    for split in splits:
        decisions[split]={a+'-vs-'+b:score(out,split,a,b) for a,b in pairs}
    write_json(out/'results.json',decisions)
    return decisions

with code.pair_lock():
    bench.preflight(cfg)
    for s in ('validation','test'):
        write_json(r/f'original-quality-{s}.json',wave(tasks[s]))

assert set(read(r/'verify/result.json'))=={'train','transfer'}
dev=run('development',['train','validation'],protocol['train_order'])
eligible=[arm for arm in ('stride','copy') if dev['train']['035-vs-'+arm]['accept']]
selected=max(eligible,key=lambda a:dev['train']['035-vs-'+a]['mean_gain'],default=None)
write_json(r/'selection.json',dict(selected_on_train=selected,eligible=eligible))
ind=run('independent',['test'],protocol['test_order'])
fallback={}
for arm in ('035','copy','stride'):
    mixed_rows=read(r/'development'/('mixed-'+arm+'.json'))['rows']
    regression=read(r/'development'/('regression-'+arm+'.json'))
    fallback[arm]=(signatures(mixed_rows)==signatures(read(r/'development/mixed-035.json')['rows'])
                   and signatures(regression)==signatures(read(r/'development/regression-035.json')))
advance=(selected is not None and fallback[selected] and dev['validation']['035-vs-'+selected]['accept'] and
         ind['test']['035-vs-'+selected]['accept'] and ind['test']['original-vs-'+selected]['accept'])
if advance:
    import shutil
    dest=Path('domains/spark/patches')/('flat-expert-allgather-'+selected)
    shutil.copytree(r/selected,dest)
    write_json(dest/'profile.json',profile)
write_json(r/'final.json',dict(recommended='039' if advance else '035',selected_on_train=selected,fallback=fallback,development=dev,independent=ind,deployed='original'))
