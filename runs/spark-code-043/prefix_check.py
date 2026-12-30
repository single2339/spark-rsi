"""Score the proposed exact-prefix activation cache against actual incremental verifier inputs."""
import base64,json,struct
from itertools import groupby
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
prev=Path('runs/spark-code-008/route-identity/measure')
def read(p):return json.loads(p.read_text())
jobs=read(prev/'protocol.json')['requests']
profile=read(prev/'profile.json')
def rows(role):
    return [list(struct.iter_unpack('<qqq',base64.b64decode(e['identity_rows'],validate=True)))
            for e in profile[role] if 'identity_rows' in e]
waves=rows('head')
assert waves==rows('worker')
gold={x['name']:x['reply'] for x in profile['head'] if 'reply' in x}
tokens=[q['prompt']+gold[q['name']] for q in jobs]
# Prime an unlimited exact cache with all prompt positions, including rows actually evicted by windowing.
seen={tuple(q['prompt'][:i]) for q in jobs for i in range(1,len(q['prompt'])+1)}
records=[]
for wave in waves:
    computed=[]
    for slot,stream in groupby(wave,key=lambda row:row[0]):
        stream=list(stream)
        first=stream[0][1]
        # Each stream starts at a committed prefix. Append actual provisional engine inputs, including wrong drafts.
        prefix=tokens[slot][:first]
        assert len(prefix)==first and stream[0][2]==tokens[slot][first]
        for _,position,token in stream:
            assert len(prefix)==position
            prefix.append(token)
            computed.append(tuple(prefix))
    records.append(dict(rows=len(computed),available_before_group=sum(k in seen for k in computed)))
    seen.update(computed)
n=sum(x['rows'] for x in records)
hits=sum(x['available_before_group'] for x in records)
write_json(r/'prefix-check.json',dict(verified_input_rows=n,hits=hits,hit_fraction=hits/n,groups=records,
 scope='Historical four-request training trace, genuine 13 incremental target invocations on both ranks. Unlimited exact cache primed with all prompt rows, including rows the runtime could already have evicted. Full prior token sequence and position required. Prior accepted tokens reconstruct the committed prefix; each evaluated branch uses the IDs actually submitted. The experiment does not reuse benchmark requests across trials.'))
