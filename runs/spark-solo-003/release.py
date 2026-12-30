import json,subprocess,sys,time,threading,shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import ssh,pair_lock
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
decision=read(r/'decision.json');arm=decision['selected']
if not decision['qualified']:
    write_json(r/'release-decision.json',dict(deployed=False,active='solo-002'));sys.exit(0)
old=Path('runs/spark-solo-002/release')
d=r/'release';d.mkdir(exist_ok=False)
cfg=read('domains/spark/engine-config.json')
for n in ['images.py','rollback.sh','verify.py','install.py']:
    s=(old/n).read_text().replace('solo-002','solo-003')
    if n=='images.py':
        start=s.index("m=json.loads(Path(");end=s.index('\ncfg=',start)
        s=s[:start]+"m=json.loads(Path("+repr(str(r/arm/'build/builds.json'))+").read_text())"+s[end:]
    if n=='install.py':
        s=s.replace('deployments/035/local.sh.035','deployments/solo-002/local.sh.solo-002').replace('local/tensorfold-rsi:035','local/tensorfold-rsi:solo-002')
    (d/n).write_text(s)
with pair_lock():
    bench.preflight(cfg)
    subprocess.run([sys.executable,str(d/'images.py')],check=True)
    with (d/'install.py').open('rb') as f:
        subprocess.run(['ssh','-o','BatchMode=yes',cfg['hosts'][0],'python3 -'],stdin=f,check=True)
    try:
        subprocess.run([sys.executable,str(d/'verify.py')],check=True)
        tests=read('runs/spark-code-045/workloads.json')['train']
        oldrows=read(old/'multi-quality.json')
        gate=threading.Barrier(len(tests))
        def ask(q):
            gate.wait(timeout=10)
            return bench.request_task(cfg,q,time.monotonic())
        with ThreadPoolExecutor(len(tests)) as pool:rows=list(pool.map(ask,tests))
        for x,y in zip(rows,oldrows,strict=True):
            assert x['ok'] and all(x[k]==y[k] for k in ['id','text','usage','finish_reason']) and x['engine']['token_sha']==y['engine']['token_sha']
        write_json(d/'multi-quality.json',rows)
        prompts=read('runs/spark-solo-002/historical-protocol.json')['independent']
        ref=read('runs/spark-solo-002/release/production-test.json')['rows'][:3]
        singles=[]
        for j in [0,0,1,2,0,1,2]:
            q=dict(id=str(j),prompt=prompts[j],expected='',check='exact',max_tokens=768)
            x=bench.request_task(cfg,q,time.monotonic())
            y=ref[j]
            assert all(x[k]==y[k] for k in ['text','usage','finish_reason']) and x['engine']['token_sha']==y['engine']['token_sha']
            x.pop('ok');singles.append(x)
        rows=singles[1:];tot=sum(x['usage']['completion_tokens'] for x in rows)
        write_json(d/'production-test.json',dict(tps=(tot-len(rows))/sum(x['tpot_s']*(x['usage']['completion_tokens']-1) for x in rows),e2e=tot/sum(x['e2e_s'] for x in rows),ttft_s=sum(x['ttft_s'] for x in rows)/len(rows),rows=rows,health=bench.preflight(cfg)))
    except BaseException:
        ssh(cfg['hosts'][0],'bash ~/.local/state/spark-rsi/deployments/solo-003/rollback.sh',timeout=600)
        raise
    write_json(r/'release-decision.json',dict(deployed=True,active='solo-003',parent='solo-002',arm=arm,rollback='~/.local/state/spark-rsi/deployments/solo-003/rollback.sh'))
