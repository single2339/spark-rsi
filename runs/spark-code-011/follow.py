import json,subprocess,sys
from pathlib import Path
r=Path(__file__).parent
def command(*args,check=True):
    return subprocess.run([sys.executable,*map(str,args)],check=check)
def restored(path):
    if (r/path/'engine-transaction.json').exists():
        command('runs/spark-code-009/verify_restore.py','../spark-code-011/'+path)
try:
    full=command(r/'full/measure.py',check=False)
finally:
    restored('full/measure')
if full.returncode==0:
    command(r/'ncu/summary.py',r/'full/measure')
command('-m','spark_rsi.engine_code','build','--proposal',r/'service','--out',r/'build')
observer=subprocess.Popen([sys.executable,str(r/'observe.py')])
try:
    trial=command(r/'compare.py',check=False)
finally:
    restored('api')
    if (r/'api/decision.json').exists():
        try: observer.wait(timeout=12)
        except subprocess.TimeoutExpired: observer.terminate();observer.wait()
    else:
        observer.terminate();observer.wait()
if trial.returncode: raise SystemExit(trial.returncode)
decision=json.loads((r/'api/decision.json').read_text())
if 'mean_gain' not in decision.get('train',{}):
    print('No valid training comparison, skipping direct comparison.')
    raise SystemExit(0)
split='test' if decision['recommended']=='candidate' else 'train'
try:command(r/'original.py')
finally:restored('original-'+split)
