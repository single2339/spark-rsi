from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
d=json.loads((r.with_name('spark-code-031')/'workloads.json').read_text())
d['validation']=d['test']
d['test']=[dict(id='r32-'+k,prompt=p,check='exact' if isinstance(a,str) else 'json',expected=a,max_tokens=128) for k,p,a in [
('phases','The notebook says: The pump was primed. The sample turned violet. The bath was drained. Copy exactly the sentence about the sample, including punctuation.','The sample turned violet.'),
('vents','Four vents A, B, C and D have recorded flows 22, 15, 39 and 26. Return only a JSON array of the two vent labels with the smallest flows, smaller first.',['B','A']),
('depth','The depths recorded in three wells changed from 30 to 26, 22 to 19, and 34 to 29 cm. Return only a JSON array of the three decreases, in order.',[4,3,5]),
('tag','Protocol log: vial 1 had a green tag, vial 2 had a black tag, and vial 3 had an orange tag. What colour was the tag on vial 2? Return only the lowercase colour word.','black')]]
write_json(r/'workloads.json',d)
write_json(r/'protocol.json',dict(parent='023',arms=['native','suppress only next-layer weight prefetch after MoE','suppress all three decode prefetch sites'],selection='Train only, six balanced triplets after warmup. Choose the highest natural engine goodput among modified arms if above native; otherwise keep native. Measure transfer without using it to select. For selected service patch apply frozen quality, four paired API repetitions per split and compare against deployment, with original PID checks and rollback.',scope='Two Spark TP2, same model, kernels, arithmetic, 4 FIFO requests with natural stop. Count logical requested prefetch bytes, not DRAM bytes.'))
