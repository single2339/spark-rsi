"""Install a tested solo candidate using the existing 035 launcher and rollback protocol."""
import hashlib,json,shutil,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi import bench
from spark_rsi.engine_code import pair_lock,ssh
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
arm='SMALL_PADDED'
decision=read(r/'fallback-decision.json')
audit=read(r/arm/'historical/result.json')
assert decision['qualified'] and audit['match']
if audit['scores']['B']['tps']<=audit['scores']['A']['tps']:
    write_json(r/'release-decision.json',{'deployed':False,'reason':'historical prompt panel regressed','active':'035'})
    sys.exit(0)
release='solo-002'
d=r/'release';d.mkdir(exist_ok=False)
cfg=read('domains/spark/engine-config.json')
old=Path('runs/deploy-035')
def write(name,text):(d/name).write_text(text)
images=(old/'images.py').read_text().replace('runs/spark-code-035/build/builds.json',str(r/arm/'build/builds.json')).replace('local/tensorfold-rsi:035','local/tensorfold-rsi:'+release)
write('images.py',images)
rollback=(old/'rollback.sh').read_text().replace('deployments/035','deployments/'+release).replace('local.sh.035','local.sh.'+release).replace('.rollback-035-','.rollback-'+release+'-')
write('rollback.sh',rollback)
install=(old/'install.py').read_text()
i=install.index('    assert orig.count(');j=install.index('    store.mkdir',i)
install=install[:i]+'''    prior = home/'.local/state/spark-rsi/deployments/035/local.sh.035'
    assert orig == prior.read_bytes()
    assert orig.count(b'IMAGE=local/tensorfold-rsi:035\\n') == 1
    new=orig.replace(b'IMAGE=local/tensorfold-rsi:035\\n',b'IMAGE=local/tensorfold-rsi:solo-002\\n')
'''+install[j:]
install=install.replace("deployments/035'","deployments/solo-002'").replace("store/'local.sh.035'","store/'local.sh.solo-002'").replace("dry.count('local/tensorfold-rsi:035')","dry.count('local/tensorfold-rsi:solo-002')").replace("    restart_started=False","    rb=store/'rollback.sh'\n    rb.write_text("+repr(rollback)+")\n    rb.chmod(0o700)\n    restart_started=False").replace("print('035 launch","print('solo-002 launch")
write('install.py',install)
verify=(old/'verify.py').read_text().replace('deployments/035','deployments/'+release).replace('local.sh.035','local.sh.'+release)
write('verify.py',verify)
with pair_lock():
    bench.preflight(cfg)
    subprocess.run([sys.executable,str(d/'images.py')],check=True)
    h=cfg['hosts'][0]
    def remote(script):
        with script.open('rb') as f:subprocess.run(['ssh','-o','BatchMode=yes',h,'python3 -'],stdin=f,check=True)
    remote(d/'install.py')
    try:
        subprocess.run([sys.executable,str(d/'verify.py')],check=True)
        tasks=read('runs/spark-code-045/workloads.json')['train']
        ref=read(old/'035-mixed4.json')[0]['rows']
        import threading,time
        gate=threading.Barrier(len(tasks))
        def ask(q):
            gate.wait(timeout=10)
            return bench.request_task(cfg,q,time.monotonic())
        with ThreadPoolExecutor(len(tasks)) as pool: rows=list(pool.map(ask,tasks))
        for x,y in zip(rows,ref,strict=True):
            assert x['ok'] and x['finish_reason']=='stop' and all(x[k]==y[k] for k in ('id','text','usage')) and x['engine']['token_sha']==y['engine']['token_sha']
        write_json(d/'multi-quality.json',rows)
        bench.preflight(cfg)
    except BaseException:
        ssh(h,'bash ~/.local/state/spark-rsi/deployments/solo-002/rollback.sh',timeout=600)
        raise
    write_json(r/'release-decision.json',dict(deployed=True,active=release,rollback='~/.local/state/spark-rsi/deployments/solo-002/rollback.sh'))
