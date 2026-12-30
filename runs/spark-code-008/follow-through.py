from pathlib import Path
import json,subprocess,sys,time,os
from spark_rsi.bench import preflight
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
def script(path,*args):
    subprocess.run([sys.executable,str(path),*map(str,args)],check=True)
def quiet():
    for attempt in range(10):
        try:
            preflight(cfg)
            return
        except RuntimeError:
            if attempt==9:raise
            time.sleep(3)
record=json.loads((r/'api/decision.json').read_text())
assert record['status']=='restored' and (r/'api/final-health.json').is_file()
if record['recommended']=='candidate':
    quiet()
    try:script(r/'production.py')
    finally:
        if (r/'production/engine-transaction.json').is_file():script(r/'verify_restore.py','production')
else:
    quiet()
    try:script(r/'direct.py')
    finally:
        if (r/'direct-train/engine-transaction.json').is_file():script(r/'verify_restore.py','direct-train')
d=r/'route-identity'
script(d/'build.py')
quiet()
try:script(d/'profile.py')
finally:
    if (d/'measure/engine-transaction.json').exists():script(r/'verify_restore.py','route-identity/measure')
script(d/'analyze.py')
