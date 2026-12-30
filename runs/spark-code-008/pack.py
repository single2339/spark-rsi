import json,sys
from pathlib import Path
sys.path.insert(0,'runs/spark-code-007')
import package as p
r=Path(__file__).parent
proposal=r/sys.argv[1]
meta=json.loads((proposal/'proposal.json').read_text())
raw=json.loads((proposal/'response.json').read_text())['choices'][0]['message']['content'].strip()
if raw.startswith('```'): raw=raw.split('\n',1)[1].rsplit('```',1)[0]
edit=json.loads(raw)
f=meta['file']
p.files[f]=p.replace(p.files[f],edit['old'],edit['new'])
p.metadata.update(target='prefill-admission',hypothesis=meta['hypothesis'])
p.publish(r/'coalesce',p.files)
