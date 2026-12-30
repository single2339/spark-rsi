"""Measure allocation, copy, and post-prefill costs on the identical four inputs in each arm."""
import json
from pathlib import Path
from statistics import median
import sys
from spark_rsi.evolve import write_json
import os, subprocess
from concurrent.futures import ThreadPoolExecutor
from spark_rsi.engine_code import CodeController, ssh, pair_lock
from spark_rsi.bench import preflight

r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
schedule=read(r/'schedule.json')
sets=read(r.parent/'workloads.json')
prompt_ids=read(r.parent/'prefix.json')
build=read(r/'trace-build.json')['sha256']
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

results={}
for split in ('train','validation','test'):
    if split=='train':
        base=read(r.parent/'quality/035.json')['samples']['train']
        known=read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4]
        assert [q['prompt'] for q in known]==prompt_ids['train']['tokens']
    else:base=read(r.parent/f'quality/original-{split}.json')
    assert [q['id'] for q in base]==[q['id'] for q in sets[split]]
    jobs=[]
    for g,arm in enumerate(schedule):
        for j,q in enumerate(base):
            jobs.append(dict(name=f'g{g}-q{j}',prompt=prompt_ids[split]['tokens'][j],
                             max_tokens=sets[split][j]['max_tokens'],expect_sha=q['engine']['token_sha']))
    out=r/split
    if not (out/'final-health.json').exists():replay(out,build,jobs)
    def events(role,key):
        return [json.loads(l[l.index('{'):]) for l in (out/(role+'.log')).read_text().splitlines() if '"'+key+'":' in l]
    arms=events('head','direct_arm')
    assert arms==events('worker','direct_arm') and [x['direct_arm'] for x in arms]==schedule
    for arm,row in zip(schedule,arms,strict=True):
        assert (row['copies_removed']>0)==(arm==2)
        assert row['copies_removed']%16==0
    replies=events('head','reply')
    assert len(replies)==len(jobs) and all(v['equal'] and v['expect_sha'] and v['reason']=='stop' for v in replies)
    byname={x['name']:x['reply'] for x in replies}
    assert all(byname[f'g{g}-q{j}']==byname[f'g0-q{j}'] for g in range(len(schedule)) for j in range(4))
    if split=='train':assert [byname[f'g0-q{j}'] for j in range(4)]==[q['oracle'] for q in known]
    rows=events('head','rsi_batch_finished')
    assert [x['rsi_batch_finished'] for x in rows]==list(range(1,len(schedule)+1))
    stats={}
    for arm in range(3):
        group=[{**row,**trace} for j,(row,trace) in enumerate(zip(rows,arms,strict=True)) if j>=3 and schedule[j]==arm]
        assert len(group)==4 and all(v['elapsed_ms']>v['post_prefill_ms']>0 for v in group)
        samples={k:[x[k] for x in group] for k in ('elapsed_ms','post_prefill_ms','copies_removed','packed_layers')}
        stats[arm]=dict(samples=samples,median_batch_ms=median(samples['elapsed_ms']),median_post_prefill_ms=median(samples['post_prefill_ms']))
    original=stats[0]['samples']['elapsed_ms']
    for arm in (1,2):
        stats[arm]['mean_paired_speedup']=sum(a/b-1 for a,b in zip(original,stats[arm]['samples']['elapsed_ms'],strict=True))/len(original)
    results[split]=dict(arms=stats,checked_replies=len(replies))
    write_json(out/'summary.json', results[split])
write_json(r/'result.json',dict(cases=results,scope='One loaded model per input set with four requests admitted together, three warmups then four counterbalanced triples. Original allocations+pack, pooled allocations+pack, pooled+direct. Post-prefill elapsed time is measured after synchronous group prefill through the last natural completion. It excludes HTTP.'))
