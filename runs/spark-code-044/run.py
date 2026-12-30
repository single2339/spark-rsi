"""Paired serving benchmark with explicit per-position validation and original-process rollback."""
import hashlib,json,os,shutil,subprocess,sys,threading,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi import engine_code as code,bench
from spark_rsi.evolve import write_json,gate
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
cfg=read('domains/spark/engine-config.json')
tasks=read(r/'workloads.json')
proto=read(r/'protocol.json')
profile=read('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
parent=read('runs/spark-code-035/build/builds.json')
arms={'original':parent['original'],'035':parent['candidate']}
for name,d,b in [('window','service','build'),('shadow','shadow','build-shadow')]:
    manifest=read(r/b/'builds.json')
    assert manifest['original']==arms['original'] and hashlib.sha256((r/d/'candidate.patch').read_bytes()).hexdigest()==manifest['patch_sha256']
    arms[name]=manifest['candidate']
write_json(r/'arm-hashes.json',arms)
def sig(rows):
    return {x['id']:(x['text'],x['engine']['token_sha'],x['finish_reason'],x['usage'],x['ok']) for x in rows}
def wave(jobs,temps=None):
    fn=bench.http_json
    if temps is not None:
        def mod(url,body=None,timeout=60):
            if body and body.get('messages') and body.get('stream'):
                body={**body,'temperature':temps[body['messages'][0]['content']],'seed':167}
            return fn(url,body,timeout)
        bench.http_json=mod
    barrier=threading.Barrier(len(jobs)); t=time.monotonic()
    def one(q):
        barrier.wait(timeout=15)
        return bench.request_task(cfg,q,t)
    try:
        with ThreadPoolExecutor(len(jobs)) as pool: rows=list(pool.map(one,jobs))
    finally:bench.http_json=fn
    assert all(x['ok'] and x['finish_reason']=='stop' and x['engine']['token_sha'] for x in rows)
    return rows
def restore(out):
    if (out/'engine-transaction.json').exists():
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
def switch(ctrl,arm):
    ctrl.switch(ctrl.baseline if arm=='original' else profile,'original' if arm=='original' else arms[arm])
    for host,role in ctrl.nodes:
        assert code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==arms[arm][role]
def observe(ctrl,out,arm):
    logs={role:code.ssh(host,'docker logs dsv41-1017-exl3-tf 2>&1') for host,role in ctrl.nodes}
    checks={role:[json.loads(l[l.index('{"window_check"'):]) for l in log.splitlines() if '{"window_check"' in l] for role,log in logs.items()}
    result=dict(called={role:'rsi shared expert L2 window' in log for role,log in logs.items()},checked=checks['head'])
    if out.name=='quality' or arm in ('original','035'):
        assert all(v==(arm in ('window','shadow')) for v in result['called'].values()),result['called']
    assert len(set(result['called'].values()))==1
    if arm=='shadow':
        assert checks['head']==checks['worker'] and len(checks['head'])>0 and all(x['window_check']>=64 and x['bytes']==x['window_check']*5120*4 for x in checks['head'])
    return result
def qualify():
    out=r/'quality';out.mkdir()
    try:
        with code.pair_lock(),code.CodeController(cfg,out) as ctrl:
            bench.preflight(cfg)
            for sp in ('validation','test'):write_json(out/('original-'+sp+'.json'),wave(tasks[sp]))
            for arm in ('035','shadow','window'):
                switch(ctrl,arm)
                res={}
                short=dict(id='mixed-size-short',prompt='Say OK.',expected='OK',check='exact',max_tokens=12)
                sizes=[short,*tasks['train'][1:]]
                for name,jobs,temps in [('train',tasks['train'],None),('mixed_sizes',sizes,None),('greedy',tasks['regression'],None),('mixed',tasks['regression'],[0,.5,0,.5]),('sampled',tasks['regression'],[.5]*4)]:
                    tempmap={j['prompt']:t for j,t in zip(jobs,temps,strict=True)} if temps else None
                    res[name]=wave(jobs,tempmap)
                write_json(out/(arm+'.json'),dict(samples=res,diagnostic=observe(ctrl,out,arm)))
            base=read(out/'035.json')['samples']
            for arm in ('shadow','window'):
                other=read(out/(arm+'.json'))['samples']
                assert all(sig(rows)==sig(other[key]) for key,rows in base.items())
    finally:restore(out)
    write_json(out/'passed.json',dict(reference='035',modes=['greedy','mixed','sampled'],expert_calls=len(read(out/'shadow.json')['diagnostic']['checked']),expert_rows=sum(x['window_check'] for x in read(out/'shadow.json')['diagnostic']['checked']),checked_bytes=sum(x['bytes'] for x in read(out/'shadow.json')['diagnostic']['checked'])))
def stage(name,splits,order):
    out=r/name;out.mkdir()
    try:
        with code.pair_lock(),code.CodeController(cfg,out) as ctrl:
            bench.preflight(cfg)
            for i,labels in enumerate(order):
                for arm in labels:
                    print(name,i+1,arm,flush=True)
                    switch(ctrl,arm)
                    write_json(out/f'primer-{i}-{arm}.json',wave(read(r/'primer.json')))
                    for split in splits:
                        val=code.measure_grouped(cfg,tasks[split],cfg['engine_client_policy'],ctrl,out)
                        write_json(out/f'{split}-{i}-{arm}.json',val)
                        assert not val['faults'] and all(x['ok'] for x in val['rows'])
                    observe(ctrl,out,arm)
    finally:restore(out)
    decisions={}
    for sp in splits:
        def take(arm):return [read(out/f'{sp}-{i}-{arm}.json') for i in range(4)]
        decisions[sp]={}
        for other,cand in ([('035','window')] if sp!='test' else [('035','window'),('original','window'),('original','035')]):
            base,test=take(other),take(cand)
            result=gate(base,test,0,require_token_sha=True,use_mean_gain=True)
            result['signature_match']=all(sig(x['rows'])==sig(y['rows']) for x,y in zip(base,test,strict=True))
            result['accept'] &= result['signature_match']
            result['rps']={a:sum(s['metrics']['goodput_rps']*s['metrics']['elapsed_s'] for s in ss)/sum(s['metrics']['elapsed_s'] for s in ss) for a,ss in [(other,base),(cand,test)]}
            decisions[sp][other+'-vs-'+cand]=result
    write_json(out/'results.json',decisions);return decisions
if not (r/'quality/passed.json').exists():qualify()
dev=stage('development',['train','validation'],proto['train_order'])
ind=stage('independent',['test'],proto['test_order'])
advance=all(v['035-vs-window']['accept'] for v in [*dev.values(),ind['test']]) and ind['test']['original-vs-window']['accept']
if advance:
    dest=Path('domains/spark/patches/shared-expert-l2-window')
    shutil.copytree(r/'service',dest);write_json(dest/'profile.json',profile)
write_json(r/'final.json',dict(recommended='044' if advance else '035',deployed='original',development=dev,independent=ind))
