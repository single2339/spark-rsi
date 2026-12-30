from functools import partial
from pathlib import Path
import json

from spark_rsi.engine_code import CodeController, measure_grouped, pair_lock, ssh
from spark_rsi.engine_evolve import compare_engines
from spark_rsi.evolve import write_json

r = Path(__file__).parent
def load(path):
    return json.loads(Path(path).read_text())

cfg = load('domains/spark/engine-config.json')
parent = load(r/'draft-api/decision.json')
if parent['status'] != 'restored':
    raise RuntimeError('Parent comparison failed')
for label in ('parent', 'candidate'):
    regression = load(r/f'draft-api/regression-{label}.json')
    assert not regression['faults'] and regression['metrics']['quality_pass_rate'] == 1
settings = load(r/'profile.json')
manifest = load(r/'draft-build/builds.json')
tasks = load(r/'workloads.json')['train']
out = r/'draft-direct-train'
with pair_lock():
    out.mkdir()
    write_json(out/'protocol.json', dict(baseline_settings={**settings,'graphs':1}, candidate_settings=settings, baseline='deployed binaries', candidate='coalesced prefill and 8-position draft', repeats=4, tasks=tasks))
    with CodeController(cfg, out) as ctrl:
        class Arm:
            def apply(self, profile):
                label = profile['build']
                ctrl.switch({**settings, 'graphs': 1} if label == 'original' else settings, 'original' if label == 'original' else manifest[label])
                for host, role in ctrl.nodes:
                    got = ssh(host, 'docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe').split()[0]
                    assert got == manifest[label][role]
        compare_engines(Arm(), cfg, tasks, {'build':'original'}, {'build':'candidate'}, out, 4,
                        measure=partial(measure_grouped, controller=ctrl, out=out))
