"""Check whether equal causal token prefixes produced the same recorded expert input and routes."""
import base64
import json
import struct
from collections import Counter
from pathlib import Path
from spark_rsi.evolve import write_json

run=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
sets={
    'train':read(run/'prefix.json')['train']['tokens'],
    'transfer034':[q['prompt'] for q in read('runs/spark-code-034/independent-input.json')],
    'transfer039':[q['prompt'] for q in read('runs/spark-code-040/independent-input.json')],
}
results={}
for case,seqs in sets.items():
    out=Path('runs/spark-code-041/identity')/case
    ranks=[]
    for role in ('head','worker'):
        records=[json.loads(s) for s in (out/(role+'.log')).read_text().splitlines() if s.startswith('{"rsi_moe_layer"')]
        records=[v for v in records if v['kind']==0]
        assert len(records)==40*4
        stats=Counter()
        for layer in range(40):
            seen={}
            needed=set();all_experts=set()
            for j,q in enumerate(seqs):
                rec=records[4*layer+j];assert rec['rsi_moe_layer']==layer
                xs=list(struct.iter_unpack('<Q',base64.b64decode(rec['hash'],validate=True)))
                ids=list(struct.iter_unpack('<7i',base64.b64decode(rec['pick'],validate=True)))
                assert len(xs)==len(ids)<=len(q)
                offset=len(q)-len(xs)
                for i,(h,selection) in enumerate(zip(xs,ids,strict=True)):
                    prefix=tuple(q[:offset+i+1])
                    stats['rows']+=1
                    all_experts.update(selection)
                    if prefix in seen:
                        stats['shared_prefix_rows']+=1
                        other,old_ids=seen[prefix]
                        if h!=other:stats['differing_hidden_fingerprint']+=1
                        if selection!=old_ids:stats['differing_expert_ids']+=1
                        if (h,selection)==(other,old_ids):continue
                    else:seen[prefix]=(h,selection)
                    needed.update(selection)
            stats['whole_expert_reads_avoidable']+=len(all_experts-needed)
        ranks.append(dict(stats))
    assert ranks[0]==ranks[1]
    results[case]=ranks[0]
write_json(run/'hidden-prefix.json',dict(cases=results,scope='All 5120 BF16 elements are fingerprinted before each routed prefill MoE. Different 64-bit fingerprints prove unequal inputs, equality is only an optimistic match. Full ordered expert IDs are compared. Weight coefficients were not captured.'))
