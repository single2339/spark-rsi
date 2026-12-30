"""Bound unique compressed expert weights touched by legal decode batches on a recorded prefix."""
from collections import defaultdict
from pathlib import Path
import base64
import json
import math
import struct

out = Path(__file__).parent
trace = Path('runs/spark-code-008/route-identity/measure')
def read(path):
    return json.loads(path.read_text())

def unpack(fmt, encoded):
    return list(struct.iter_unpack('<' + fmt, base64.b64decode(encoded, validate=True)))

raw = read(trace/'profile.json')
prompts = read(trace/'protocol.json')['requests']
actual = {x['name']: x['reply'] for x in raw['head'] if 'reply' in x}
seq = [q['prompt'] + actual[q['name']] for q in prompts]

def parse(log):
    sizes, rounds = {}, []
    for x in log:
        if 'identity_sizes' in x:
            sizes[x['identity_sizes']] = [v for v, in unpack('Q', x['data'])]
        if 'identity_rows' in x:
            rounds.append((unpack('qqq', x['identity_rows']), {}))
        if 'identity_picks' in x:
            rounds[-1][1][x['identity_picks']] = unpack('7i', x['data'])
    return sizes, rounds

sizes, rounds = parse(raw['head'])
assert (sizes, rounds) == parse(raw['worker'])
positions = [dict() for _ in prompts]
ordered = []
for rows, layers in rounds:
    good = {}
    for i, (slot, position, token) in enumerate(rows):
        good[slot] = good.get(slot, True) and position < len(seq[slot]) and token == seq[slot][position]
        if good[slot] and position not in positions[slot]:
            positions[slot][position] = {(layer, eid) for layer in range(40) for eid in layers[layer][i]}
            ordered.append((slot, position))
assert all(sorted(p) == list(range(min(p), max(p)+1)) for p in positions)
assert len(ordered) == read(trace/'analysis.json')['correct_rows']
groups = defaultdict(lambda: defaultdict(list))
for slot, locations in enumerate(positions):
    for pos in sorted(locations):
        for expert in locations[pos]:
            groups[expert][slot].append(pos)

def separated(pos, width):
    # Two positions at least width apart cannot fit in one contiguous window of width rows.
    count, next_free = 0, -1
    for p in pos:
        if p >= next_free:
            count += 1
            next_free = p + width
    return count

def lower_bound(width, cap):
    lower = 0
    for (layer, eid), slots in groups.items():
        needed = max(separated(pos, width) for pos in slots.values())
        needed = max(needed, math.ceil(sum(map(len, slots.values())) / cap))
        lower += needed * sizes[layer][eid]
    return lower

def best_partition(order, width, cap):
    # Exact minimum for this given row order; batches may end at any legal cut.
    cost = [0] + [math.inf] * len(order)
    parent = {}
    for end in range(1, len(order)+1):
        used, counts, weight = set(), defaultdict(int), 0
        for start in range(end-1, max(-1, end-cap-1), -1):
            slot, pos = order[start]
            counts[slot] += 1
            if counts[slot] > width:
                break
            new = positions[slot][pos] - used
            weight += sum(sizes[layer][eid] for layer, eid in new)
            used.update(new)
            if cost[start] + weight < cost[end]:
                cost[end] = cost[start] + weight
                parent[end] = start
    batches = []
    i = len(order)
    while i:
        batches.append(i-parent[i])
        i = parent[i]
    return int(cost[-1]), list(reversed(batches))

# Schedules enforce contiguous per-stream positions, the stated batch cap and no use of future
# weights at runtime. Perfect token predictions and offline partition choice are optimistic.
orders = {'recorded': ordered,
          'interleaved': sorted(ordered, key=lambda item: (item[1]-min(positions[item[0]]),item[0])),
          'stream_major': sorted(ordered)}
footprint = read(Path('runs/spark-code-009/replay/summary.json'))
decode_unique = sum(sizes[layer][eid] for layer, eid in groups)
assert decode_unique == round(footprint['decode_unique_GB'] * 1e9)
prefill_bytes = round(footprint['prefill_GB'] * 1e9)
only_prefill = round(footprint['union_GB'] * 1e9) - decode_unique
result = {}
for width, cap in ((6,16), (9,16), (16,16), (24,24), (32,32), (48,48), (64,64)):
    bound = lower_bound(width, cap)
    feasible = {}
    for name, order in orders.items():
        assert all([p for s,p in order if s==slot] == sorted(positions[slot]) for slot in range(len(positions)))
        total, batches = best_partition(order, width, cap)
        assert total >= bound
        feasible[name] = dict(logical_bytes=total, batches=batches)
    result[width] = dict(max_batch_rows=cap, minimum_logical_bytes=bound,
                         separate_prefill_decode_min_bytes=bound+prefill_bytes,
                         combined_prefill_decode_min_bytes=bound+only_prefill, feasible=feasible)
(out/'route-budget.json').write_text(json.dumps(result,indent=2)+'\n')
print({w:(round(x['minimum_logical_bytes']/1e9,2),round(min(s['logical_bytes'] for s in x['feasible'].values())/1e9,2)) for w,x in result.items()})
