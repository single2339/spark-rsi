"""Freeze request splits and measure the strongest possible within-batch prefix reuse."""
import json
from pathlib import Path
from spark_rsi.bench import http_json, preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json
r = Path(__file__).parent
prior = r.with_name('spark-code-045')
tasks = json.loads((prior/'workloads.json').read_text())
tasks['validation'] = tasks['test']
tasks['test'] = [dict(id='r46-'+name,prompt=p,expected=answer,check='exact' if isinstance(answer,str) else 'json',max_tokens=128) for name,p,answer in [
    ('place','The warehouse stores felt in bay C, cork in bay J, and clay in bay Z. Which bay holds cork? Reply with only the uppercase bay letter.','J'),
    ('steps','Four readings are 12, 18, 28, 43. Give only the JSON array [first increase, second increase, third increase] with the three numbers. No explanation or Markdown.',[6,10,15]),
    ('sentence','The checklist reads: Open the gate. Inspect the rail. Seal the packet. Copy exactly the sentence about the rail, including its final period.','Inspect the rail.'),
    ('digits','The crates are marked A5, B2, and C8, in that order. Return only a JSON array of their three numbers.',[5,2,8])]]
assert len({q['prompt'] for jobs in tasks.values() for q in jobs})==sum(map(len,tasks.values()))
write_json(r/'workloads.json', tasks)
(r/'primer.json').write_bytes((prior/'primer.json').read_bytes())
(r/'protocol.json').write_text((prior/'protocol.json').read_text().replace('"tiles"', '"direct"'))
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
def measure(tokens):
    seen=set()
    hits=[]
    for seq in tokens:
        reused=0
        for n in range(1,len(seq)+1):
            prefix=tuple(seq[:n])
            if prefix in seen: reused+=1
            seen.add(prefix)
        hits.append(reused)
    return dict(input_rows=sum(map(len,tokens)),distinct_prefixes=len(seen),reusable_rows=sum(hits),hits=hits,
                blocks={k:sum(n//k*k for n in hits) for k in (8,16,32,64)})
reports={}
with pair_lock():
    preflight(cfg)
    for split,qs in tasks.items():
        tokens=[]
        for q in qs:
            body=dict(model=cfg['model'],messages=[dict(role='user',content=q['prompt'])],chat_template_kwargs=dict(thinking=False),add_generation_prompt=True)
            with http_json(cfg['endpoint']+'/tokenize',body) as resp:tokens.append(json.load(resp)['tokens'])
        reports[split]={**measure(tokens),'tokens':tokens}
write_json(r/'prefix.json',reports)
