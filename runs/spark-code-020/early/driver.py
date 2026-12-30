"""Measure the cost of verifying a known first segment during target prefill."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from spark_rsi.engine_code import CodeController, pair_lock, ssh
from spark_rsi.bench import preflight


def replay(cfg,profile,binary,rows,out):
    out.mkdir()
    try:
        with pair_lock(), CodeController(cfg,out) as ctrl:
            preflight(cfg)
            ctrl.phase,ctrl.current='changing',None
            ctrl.journal()
            for host,role in ctrl.nodes:
                ctrl.remote(host,role,'stop')
            for host,role in ctrl.nodes:
                ctrl.remote(host,role,'prepare',phase_profile=True,requests=rows,profile=profile,inflight=4,binary=binary,nsight_compute=False)
            for host,role in reversed(ctrl.nodes):
                ctrl.remote(host,role,'start')
            def collect(node):
                host,role=node
                status=ssh(host,'docker wait dsv41-1017-exl3-tf',timeout=240).strip()
                log=ssh(host,'docker logs dsv41-1017-exl3-tf 2>&1')
                (out/f'{role}.log').write_text(log)
                assert status=='0',role
                return role,[json.loads(l) for l in log.splitlines() if l.startswith('{')]
            with ThreadPoolExecutor(2) as pool:
                ranks=dict(pool.map(collect,ctrl.nodes))
    finally:
        journal=out/'engine-transaction.json'
        if journal.exists() and json.loads(journal.read_text())['phase']!='snapshot_failed':
            subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py','../spark-code-020/early/'+out.name],check=True)

    return ranks
