"""Capture actual short-gate dispatch in service processes, including their executable hashes."""
import subprocess,time,json
from pathlib import Path
r=Path(__file__).parent
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
manifest=json.loads((r/'build/builds.json').read_text())['candidate']
out={}
while len(out)<2:
 for role,host in zip(('head','worker'),cfg['hosts']):
    if role in out:continue
    p=subprocess.run(['/usr/bin/ssh','-oBatchMode=yes',host,
        "id=$(docker inspect -f '{{.Id}}' dsv41-1017-exl3-tf) && docker logs \"$id\" 2>&1 | grep -m1 'dsv41 short gate tile=16' && docker exec \"$id\" sha256sum /proc/1/exe"],
        capture_output=True,text=True,timeout=12)
    lines=p.stdout.strip().splitlines()
    if p.returncode==0 and len(lines)==2 and lines[1].split()[0]==manifest[role]:
        out[role]=dict(host=host,marker=lines[0],binary=manifest[role])
        (r/'dispatch.json').write_text(json.dumps(out,indent=2)+'\n')
 if (r/'api/final-health.json').exists():break
 time.sleep(2)
