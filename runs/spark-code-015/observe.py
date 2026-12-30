"""Capture actual short-gate dispatch in service processes, including their executable hashes."""
import subprocess,time,json
from pathlib import Path
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
manifest=json.loads((r/'build/builds.json').read_text())['candidate']
out={}
while len(out)<2 or not out.get('head',{}).get('cap'):
 for role,host in zip(('head','worker'),cfg['hosts']):
    if role in out and (role=='worker' or out[role].get('cap')):continue
    p=subprocess.run(['/usr/bin/ssh','-oBatchMode=yes',host,
        "id=$(docker inspect -f '{{.Id}}' dsv41-1017-exl3-tf) && docker logs \"$id\" 2>&1 | grep -m1 'dsv41 short gate tile=16' && docker logs \"$id\" 2>&1 | grep -m1 'wide_draft_steps' && docker exec \"$id\" sha256sum /proc/1/exe"],
        capture_output=True,text=True,timeout=12)
    lines=p.stdout.strip().splitlines()
    if p.returncode==0 and len(lines)==3 and lines[2].split()[0]==manifest[role]:
        cap = ''
        if role=='head':
            cp=subprocess.run(['/usr/bin/ssh','-oBatchMode=yes',host,"docker logs dsv41-1017-exl3-tf 2>&1 | grep -m1 'rsi per-stream cap'"],capture_output=True,text=True,timeout=12)
            cap=cp.stdout.strip()
        out[role]=dict(host=host,gate=lines[0],draft=lines[1],binary=manifest[role],cap=cap)
        (r/'dispatch.json').write_text(json.dumps(out,indent=2)+'\n')
 if (r/'api/final-health.json').exists():break
 time.sleep(2)
