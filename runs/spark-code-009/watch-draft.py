import json,time,subprocess
from pathlib import Path
r=Path(__file__).parent
out=r/'draft-api'
state={}
while True:
    if (out/'engine-transaction.json').exists():
        tx=json.loads((out/'engine-transaction.json').read_text())
        for host,role in tx['nodes']:
            if role in state:continue
            x=subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes',host,
                "docker logs dsv41-1017-exl3-tf 2>&1 | grep -F '{\"wide_draft_steps\":' | tail -1"],capture_output=True,text=True,timeout=10)
            line=x.stdout.strip();start=line.find('{"wide_draft_steps":')
            if start>=0:
                v=json.loads(line[start:]);assert v['wide_draft_steps']>5
                state[role]=v
        if len(state)==2:
            (out/'wide-dispatch.json').write_text(json.dumps(state,indent=2)+'\n');break
        if json.loads((out/'decision.json').read_text())['status'] not in ('running','starting'):break
    elif (r/'draft-build/build.log').exists() and 'error:' in (r/'draft-build/build.log').read_text():break
    time.sleep(12)
print(state)
