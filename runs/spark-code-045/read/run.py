"""Measure a single GPU weight read for the four independent requests on the two real ranks."""
import json
from pathlib import Path
from statistics import median
import sys

from spark_rsi.evolve import write_json
sys.path.insert(0, 'runs/spark-code-019/prefix')
from driver import replay

run = Path(__file__).parent
def load(path):
    return json.loads(Path(path).read_text())

cfg = load('domains/spark/engine-config.json')
profile = load('domains/spark/patches/grouped-greedy-prompt-head/profile.json')
weights = load(run.parent / 'weights/result.json')
requests = load(run.parent / 'weights/independent-input.json')
binary = load(run / 'trace-build.json')['sha256']
out = run / 'capture'
if not (out / 'final-health.json').exists():
    args = [{k: q[k] for k in ('name', 'prompt', 'max_tokens')} for q in requests]
    replay(cfg, profile, binary, args, out)
result = {}
for rank in weights['ranks']:
    role = rank['rank']
    records = [json.loads(line) for line in (out / (role + '.log')).read_text().splitlines() if line.startswith('{')]
    if role == 'head':
        answers = [v for v in records if 'reply' in v]
        assert len(answers) == 4 and all(v['reason'] == 'stop' for v in answers)
        assert {v['name']: v['reply'] for v in answers} == {q['name']: q['oracle'] for q in requests}
    samples = [v for v in records if 'rsi_scan' in v]
    assert [v['rep'] for v in samples] == list(range(5))
    expert = rank['scanned_expert_bytes']
    total = expert + rank['partial_dense_and_vocab_bytes']
    assert all(v['experts'] == expert and v['bytes'] == total and v['rsi_scan'] == v['split'] == 0 for v in samples)
    ms = median(v['ms'] for v in samples[1:])
    result[role] = dict(expert_bytes=expert, bytes_read=total, segments=samples[0]['segments'],
                        median_ms=ms, logical_gb_per_s=total/ms/1e6, samples=samples)
write_json(run / 'result.json', dict(ranks=result, budget_ms=weights['complete_fivefold_four_request_budget_ms'],
    full_answers_checked=4, scope='Cold joint target route known in advance. GPU events include reading the identified live model addresses once per launch pass and reducing a checksum per segment. Four repetitions after warmup. No projection arithmetic, draft creation, HTTP or interconnect in these timing spans. This is a measured read-only implementation, not a universal bandwidth ceiling.'))
