"""Replay FIFO halves on observed real routes and account for repeated expert weights."""
import base64
import json
import struct
from pathlib import Path
from spark_rsi.evolve import write_json

root = Path(__file__).parent
source = root.with_name('spark-code-008')/'route-identity/measure'
raw = json.loads((source/'profile.json').read_text())
reference = json.loads((root.with_name('spark-code-006')/'routes-16/summary.json').read_text())

def decode(text, fmt):
    return list(struct.iter_unpack('<'+fmt, base64.b64decode(text, validate=True)))

def count(events):
    sizes = {}
    observed = []
    for e in events:
        if 'identity_sizes' in e:
            sizes[e['identity_sizes']] = [v for v, in decode(e['data'], 'Q')]
        if 'identity_rows' in e:
            slots = [s for s,_,_ in decode(e['identity_rows'], 'qqq')]
            assert set(slots) <= set(range(4))
            observed.append({'joint':0, 'separate':0, 'layers':[]})
        if 'identity_picks' in e:
            i = e['identity_picks']
            picks = decode(e['data'], '7i')
            assert len(picks)==len(slots)
            a, b = set(), set()
            for slot, row in zip(slots,picks):
                (a if slot < 2 else b).update(row)
            assert all(0 <= expert < len(sizes[i]) for expert in a|b)
            joint = sum(sizes[i][j] for j in a|b)
            separate = joint + sum(sizes[i][j] for j in a&b)
            observed[-1]['joint'] += joint
            observed[-1]['separate'] += separate
            observed[-1]['layers'].append(i)
    assert len(observed)==13 and all(sorted(e.pop('layers'))==list(range(40)) for e in observed)
    return observed

ranks = {rank:count(raw[rank]) for rank in ('head','worker')}
assert ranks['head']==ranks['worker']
for rank, rounds in ranks.items():
    for e, base in zip(rounds,reference[rank]['rounds'],strict=True):
        assert e['joint']==base['gate_up']+base['down']
joint = sum(e['joint'] for e in ranks['head'])
separate = sum(e['separate'] for e in ranks['head'])
report = dict(source='008/route-identity/measure. Four real training requests, original 16-row verification grouping. Fixed starts; excludes prefill. Logical compressed weight bytes accessed per rank, not physical memory transfers.',
              groups=[[0,1],[2,3]], joint_bytes=joint, split_bytes=separate,
              additional_bytes=separate-joint, increase=(separate/joint-1), rounds=ranks['head'],
              review='Do not credit reuse across two separate launches without measuring shared cache residency. Expert weights are resident on the GPUs. Time their kernels and stream dependency events, not an assumed per-expert H2D copy. The quick gate for progress is a positive paired ordinary-service mean with exact complete responses on training, validation and fresh independent cases. The fivefold test uses whole-batch EOS, not median first content.')
write_json(root/'next-review.json',report)
print(joint, separate, report['increase'])
