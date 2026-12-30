"""If an early gate fails, still measure the frozen test against its direct parent."""
import json,os,subprocess,sys
from functools import partial
from pathlib import Path
from spark_rsi import engine_code as code
from spark_rsi.bench import preflight
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json

r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
if read(r/'api/decision.json').get('train',{}).get('reason','').startswith('candidate failed:') or (r/'api/test/decision.json').exists():
    sys.exit(0)
cfg=read('domains/spark/engine-config.json')
profile=read('domains/spark/patches/grouped-gather-adaptive-draft/profile.json')
tasks=read(r/'workloads.json')['test']
hashes={label:read(folder/'builds.json')['candidate'] for label,folder in [('parent',r.with_name('spark-code-023')/'build'),('candidate',r/'build')]}
out=r/'parent-audit';out.mkdir()
write_json(out/'protocol.json',dict(eligible=False,reason='Frozen candidate after preceding gate failure',profile=profile,arms=hashes,tasks=tasks,repeats=4))
try:
    with code.pair_lock():
        preflight(cfg)
        with code.CodeController(cfg,out) as ctrl:
            class Arm:
                def apply(self,settings):
                    h=hashes[settings['build']]
                    ctrl.switch(profile,h)
                    for host,role in ctrl.nodes:
                        assert code.ssh(host,'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]==h[role]
            compare_engines(Arm(),cfg,tasks,{**profile,'build':'parent'},{**profile,'build':'candidate'},out,4,
                            measure=partial(code.measure_grouped,controller=ctrl,out=out))
finally:
    if (out/'engine-transaction.json').exists():
        subprocess.run([sys.executable,'runs/spark-code-009/verify_restore.py',os.path.relpath(out,'runs/spark-code-009')],check=True)
