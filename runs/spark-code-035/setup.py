import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
d=read('runs/spark-code-033/workloads.json')
d['validation']=read('runs/spark-code-034/independent-tasks.json')
d['test']=[dict(id='r35-'+k,prompt=p,check='exact' if isinstance(a,str) else 'json',expected=a,max_tokens=128) for k,p,a in [
('lamp','Bench notes: the brass lamp used a blue filter, and the steel lamp used an amber filter. Which filter did the steel lamp use? Return only the lowercase colour word.','amber'),
('crates','Crates J, K, L and M weigh 19, 25, 11 and 15 kg. Return only a JSON array of the labels of the three lightest crates, lightest first.',['L','M','J']),
('steps','The technician wrote: Release the latch. Lift the housing. Wipe the gasket. Copy exactly the complete sentence about the housing, with its punctuation.','Lift the housing.'),
('rises','Temperature rose from 11 to 17, from 8 to 12, and from 13 to 21 degrees in three runs. Return only a JSON array of the three increases, in order.',[6,4,8])]]
write_json(r/'workloads.json',d)
write_json(r/'protocol.json',dict(parent='023',eligibility='Real TP2 text group with 2 to 4 requests; each uses greedy sampling. Each request provides one prompt row; no teacher or future token IDs.',gate='Use original-qualified regression, four paired full natural answers per repeat and four repeats per split. Require positive mean improvement at every split, exact output parity and SLO. Restore deployment after tests.'))
