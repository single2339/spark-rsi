import json,subprocess,sys,time
from pathlib import Path
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
def call(name,*args):subprocess.run([sys.executable,'-u',str(r/name),*args],check=True)
while not (r/'selection.json').exists():time.sleep(2)
sel=read(r/'selection.json');arm=sel['selected']
while not (r/arm/'confirm/health-after.json').exists():time.sleep(2)
for trial in sel['training']:
 if not (r/trial/'build/head-kernel.json').exists():call('head_compile.py',trial)
if not (r/arm/'diagnostic/trace-build.json').exists():call('diagnostic.py',arm)
call('check_kernel.py',arm)
call('confirm_decision.py')
call('release.py')
active=read(r/'release-decision.json')['active']
call('health.py','runs/spark-'+active+'/release')
