import subprocess,sys,json
from pathlib import Path
r=Path(__file__).parent
def run(*args):
    subprocess.run([sys.executable,*map(str,args)],check=True)
def restore(name):
    if (r/name/'engine-transaction.json').exists():
        run('runs/spark-code-009/verify_restore.py','../spark-code-012/'+name)
obs=subprocess.Popen([sys.executable,r/'observe.py'])
try:
    run('-m','spark_rsi.engine_code','compare','--profile',r/'profile.json',
        '--parent-builds','runs/spark-code-008/build/builds.json','--builds',r/'build/builds.json',
        '--tasks',r/'workloads.json','--repeats','5','--out',r/'api')
finally:
    restore('api')
    obs.terminate()
    obs.wait()
d=json.loads((r/'api/decision.json').read_text())
if 'mean_gain' in d.get('train',{}):
    run(r/'original.py')
