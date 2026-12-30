import json,subprocess,sys
from pathlib import Path
r=Path(__file__).parent
def call(name,*args):
    subprocess.run([sys.executable,'-u',str(r/name),*args],check=True)
call('reconcile.py')
call('selected_trace.py')
call('release.py')
state=json.loads((r/'release-decision.json').read_text())
call('health.py',str(r.parent/('spark-'+state['active'])/'release'))
call('record.py')
