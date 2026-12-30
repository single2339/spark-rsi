"""Compare the complete candidate and deployed TensorFold profiles after the parent comparison."""
import json
from pathlib import Path
from functools import partial

from spark_rsi.engine_code import CodeController, measure_grouped, pair_lock, ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json

root = Path(__file__).parent
def read(path):
    return json.loads(path.read_text())

decision = read(root/'api/decision.json')
assert decision['status']=='restored'
recovered = read(root/'api/final-health.json')
assert all(node['running'] and node['lease_released'] for node in recovered['nodes'].values())
for label in ('candidate', 'parent'):
    sample = read(root/f'api/regression-{label}.json')
    assert not sample['faults'] and sample['metrics']['quality_pass_rate'] == 1
split = 'test'  # Locked audit, also for candidates rejected on the training split.
tasks = read(root/'workloads.json')[split]
cfg = read(Path('domains/spark/engine-config.json'))
manifest = read(root/'build/builds.json')
candidate = read(root/'profile.json')
out = root/f'original-{split}'
def compare():
    with pair_lock():
        out.mkdir()
        with CodeController(cfg, out) as ctrl:
            baseline = dict(ctrl.baseline)
            assert baseline == dict(parallel=8, drafts=1, graphs=1)
            class Arm:
                def apply(self, profile):
                    label = profile['build']
                    ctrl.switch(baseline if label == 'original' else candidate,
                                'original' if label == 'original' else manifest[label])
                    for host, role in ctrl.nodes:
                        exe = ssh(host, 'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]
                        assert exe == manifest[label][role]
            write_json(out/'protocol.json', dict(split=split, tasks=tasks, baseline=baseline,
                        candidate=candidate, repeats=5, reference='unaltered production binary'))
            compare_engines(Arm(), cfg, tasks, {'build':'original'}, {'build':'candidate'}, out, 5,
                            measure=partial(measure_grouped, controller=ctrl, out=out))

try:
    compare()
finally:
    if (out/'engine-transaction.json').exists():
        import subprocess, sys
        subprocess.run([sys.executable, 'runs/spark-code-009/verify_restore.py', '../spark-code-012/original-test'], check=True)
