from pathlib import Path
import json,subprocess,sys
from spark_rsi.engine_code import pair_lock,phase_profile
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
n=int(sys.argv[1]);cfg=read('domains/spark/engine-config.json');sha=read(r/'build/builds.json')['candidate']['worker']
base=read('runs/spark-code-005/train/protocol.json')['profile']
out=r/f'patched-{n}'
tasks=read('runs/spark-code-005/workloads.json')['train']
def cmd(host,command,**opts):
 return subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',host,command],check=True,**opts)
with pair_lock():
 dest=f'.local/state/spark-rsi/builds/{sha}'
 binary=cmd(cfg['hosts'][1],f'cat {dest}/tf-dsv41-lanes',capture_output=True).stdout
 import hashlib
 assert hashlib.sha256(binary).hexdigest()==sha
 cmd(cfg['hosts'][0],f'set -eu; umask 077; mkdir -p {dest}; t=$(mktemp {dest}/.install.XXXXXX); trap \'rm -f "$t"\' EXIT; cat > "$t"; test "$(sha256sum < "$t" | cut -d" " -f1)" = {sha}; chmod 0555 "$t"; mv "$t" {dest}/tf-dsv41-lanes',input=binary)
 phase_profile(cfg,tasks,{**base,'round_rows':n},out,sha,expert_markers=False)
 def replies(rows):return {row['name']:(row['reply'],row['reason']) for row in rows if 'reply' in row}
 d=read(out/'profile.json')
 assert replies(d['head'])==replies(read('runs/spark-code-005/train/profile.json')['head'])
 print([row for row in d['head'] if 'profile' in row or 'requests' in row])
