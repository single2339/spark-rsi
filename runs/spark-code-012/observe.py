import json, subprocess, time
from pathlib import Path
r = Path(__file__).parent/'api'
seen = set()
while True:
    if (r/'engine-transaction.json').exists():
        try:
            lines = subprocess.run(['/usr/bin/ssh','-o','BatchMode=yes','nash@spark-8a95.local',
                "docker logs dsv41-1017-exl3-tf 2>&1 | grep -F span_verify_rows | tail -40"],
                capture_output=True, text=True, timeout=10).stdout
            for line in lines.splitlines():
                ix=line.find('{"span_verify_rows"')
                if ix >= 0:
                    seen.add(json.loads(line[ix:])['span_verify_rows'])
            if seen:
                (r/'span-dispatch.json').write_text(json.dumps(sorted(seen))+'\n')
        except (ValueError,subprocess.TimeoutExpired):
            pass
    if (r/'decision.json').exists() and json.loads((r/'decision.json').read_text())['status'] != 'running':
        break
    time.sleep(3)
