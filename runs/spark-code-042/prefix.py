"""Check the on-box proposal using exact token tuples inside one cold batch."""
import collections,json
from pathlib import Path
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
cases={'train':read('runs/spark-code-032/wide/train-protocol.json')['requests'][:4],
       'transfer034':read('runs/spark-code-034/independent-input.json'),
       'transfer039':read('runs/spark-code-040/independent-input.json'),'fresh042':read(r/'live/independent-input.json')}
out={}
for name,qs in cases.items():
    out[name]={}
    for mode in ('prompt','oracle_joint'):
        freq=collections.Counter()
        for q in qs:
            tokens=q['prompt']+(q['oracle'][:-1] if mode=='oracle_joint' else [])
            freq.update(tuple(tokens[:i]) for i in range(1,len(tokens)+1))
        total=sum(freq.values());reuse=total-len(freq)
        out[name][mode]=dict(input_positions=total,eligible_repeated_rows=reuse,max_shared_prefix_length=max((len(k) for k,n in freq.items() if n>1),default=0),row_fraction=reuse/total)
(r/'prefix-result.json').write_text(json.dumps(dict(cases=out,scope='Exact equality of complete token prefixes within a cold four-request batch only. Uncut, per-input token row counts. A hit is necessary but not sufficient: engine position/shape, model and cache state still need verification. A row fraction is not a timing bound.'),indent=2)+'\n')
print(out)
