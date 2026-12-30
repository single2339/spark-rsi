"""Check proposed byte consumers and quantify the training-only Engram opportunity."""
from pathlib import Path
from statistics import median
import json
from spark_rsi.evolve import write_json

r = Path(__file__).parent
upstream = Path('runs/spark-code-001/upstream/zig/src/families/dsv41')
source = (upstream/'round.zig').read_text()
assert 'e.gatherF32(rd.pm, rd.gm, R * d);\n        try rd.mark(e, .gather_m);' in source
core = source.split('try tri_attn.sparseAttn(t, .{', 1)[1].split('try rd.mark(e, .a_core);', 1)[0]
assert '.wsrc = ring' in core and '.out = rd.o' in core
warm = json.loads(Path('runs/spark-code-024/warm/train/result.json').read_text())
raw = json.loads(Path('runs/spark-code-006/budget/production.json').read_text())
budget = median(s['elapsed'] for s in raw['samples'] if s['full']) * 1000 / 5
split = {}
for role in ('head', 'worker'):
    p = warm[role]
    remainder = p['prefill_ms'] - p['exclusive_ms']['replay_and_engram']
    split[role] = dict(prefill_ms=p['prefill_ms'], replay_and_engram_ms=p['exclusive_ms']['replay_and_engram'],
                       remaining_if_entire_phase_free_ms=remainder, remaining_over_goal=remainder/budget)
timings = {}
for mode in ('forward','reverse'):
    data = [json.loads(l) for l in (r/'route-pairs'/('train-'+mode)/'head.log').read_text().splitlines() if l.startswith('{')]
    pre, = [x['prefill_engram_ms'] for x in data if 'prefill_engram_ms' in x]
    dec, = [x['engram'] for x in data if 'engram' in x]
    assert pre['calls'] == 80
    timings[mode] = dict(calls_per_batch=8, prefill_row_preparation_ms_per_batch=pre['rows']*8,
                         decode_host_ms_per_round=dec)
write_json(r/'next-reviewed.json',dict(
    training_budget_ms=budget, warm_phase_bound=split, train_trace_host_timers=timings,
    decision='Reject expert repacking for gather_m/a_core: those sites gather activations and run sparse attention, respectively. No expert matrix input there.',
    direction='Grouped prefill calls synchronous engramApply per stream. Its fallback computes hashes for both layers on each call. Test staging actual hashed table rows by request and layer; retain independent buffers and error paths. Native decode already submits both layers ahead.',
    limitation='Host timers include synchronization. Cold first batch included in the 10-burst means. Elimination of the whole measured prefill phase is an optimistic isolated bound, not a service speedup.'))
