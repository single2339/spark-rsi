"""Collect once-per-process short and wide dispatch markers during the paired trial."""
import json
import re
import subprocess
import time
from pathlib import Path
root = Path(__file__).parent
out = root / 'api'
cfg = json.loads(Path('domains/spark/engine-config.json').read_text())
evidence = {}
while True:
    if (out / 'engine-transaction.json').exists():
        for host in cfg['hosts']:
            written = evidence.setdefault(host, {})
            if len(written) == 3:
                continue
            log = subprocess.run(['/usr/bin/ssh', '-o', 'BatchMode=yes', host,
                "docker logs dsv41-1017-exl3-tf 2>&1 | grep -E 'rsi native five|wide_draft_steps|rsi target rows' | tail -3"],
                text=True, capture_output=True, timeout=12).stdout
            for key, pattern in [('native', r'rsi native five steps=\d+ streams=\d+'),
                                 ('target', r'rsi target rows=\d+ experts=384'),
                                 ('wide', r'\{"wide_draft_steps":\d+\}')]:
                hit = re.search(pattern, log)
                if hit:
                    written[key] = hit.group()
        if all(len(evidence[h]) == 3 for h in cfg['hosts']):
            break
    decision = out / 'decision.json'
    if decision.exists() and json.loads(decision.read_text())['status'] not in ('starting','running'):
        break
    time.sleep(3)
(out / 'draft-dispatch.json').write_text(json.dumps(evidence, indent=2) + '\n')
