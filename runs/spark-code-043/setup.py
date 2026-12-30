import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
prior=r.with_name('spark-code-041')
w=json.loads((prior/'workloads.json').read_text())
w['validation']=json.loads(Path('runs/spark-code-042/live/tasks.json').read_text())
w['test']=[dict(id='r43-'+name,prompt=text,expected=answer,check='exact' if isinstance(answer,str) else 'json',max_tokens=128) for name,text,answer in [
('label','An archive lists packet P9 in drawer J, packet P3 in drawer R, and packet P2 in drawer K. Return only the uppercase drawer letter for P3.','R'),
('gaps','A lab clock records four pulses at times 8, 19, 34, and 51 seconds. Return only the three consecutive time gaps in order as a JSON array of integers.',[11,15,17]),
('memo','The test memo says: Inspect the latch. Clean the seal. Record the drift. Copy exactly the sentence that mentions cleaning, including its final period.','Clean the seal.'),
('codes','Read the sample codes in order: C2, A9, D4. Return their numerical parts in the same order as a JSON array of integers.',[2,9,4])]]
assert len({q['prompt'] for ds in w.values() for q in ds})==sum(map(len,w.values()))
write_json(r/'workloads.json',w)
(r/'primer.json').write_bytes((prior/'primer.json').read_bytes())
s=(prior/'protocol.json').read_text().replace('"reuse"','"tail"')
(r/'protocol.json').write_text(s)
q=(prior/'run.py').read_text().replace("'reuse'","'tail'").replace('-vs-reuse','-vs-tail').replace('rsi reusing converted router weights','rsi final expert rows').replace('router_check','tail_check').replace("and {x['long'] for x in checks['head']}=={0,1}","and len(checks['head'])>0 and all(x['tail_check']>=64 and 2<=x['kept']<=8 for x in checks['head'])").replace('checked_router_calls','checked_final_layer_calls').replace('checked_router_rows','original_final_layer_rows').replace("sum(x['rows'] for x in read(out/'shadow.json')","sum(x['tail_check'] for x in read(out/'shadow.json')").replace("grouped-router-conversion","final-prompt-expert-rows").replace("recommended='041'","recommended='043'")
(r/'run.py').write_text(q)
