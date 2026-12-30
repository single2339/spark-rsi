import json
from pathlib import Path
from spark_rsi.evolve import write_json
r = Path(__file__).parent
work = json.loads((r.with_name('spark-code-029')/'workloads.json').read_text())
work['test'] = [dict(id=key,prompt=p,expected=answer,check='exact' if isinstance(answer,str) else 'json',max_tokens=128) for key,p,answer in [
('r30-dry','Four samples were dried. Initial and final masses were (20, 14), (18, 16), (24, 17) and (19, 17) grams. Return only a JSON array of the four mass losses in the given order.',[6,2,7,2]),
('r30-solvent','The technician wrote: The chamber was cleaned. The solvent evaporated before weighing. The empty vial was then sealed. Copy exactly the sentence describing the solvent, including punctuation.', 'The solvent evaporated before weighing.'),
('r30-peak','Measured peak areas for samples L, M, N and P were 34, 59, 17 and 41. Return only a JSON array of the two sample labels with the largest areas, largest first.',['M','P']),
('r30-colour','Observation at 09:00: amber. Observation at 10:00: blue. Observation at 11:00: clear. What colour was recorded at 10:00? Return only the lowercase colour word.','blue')]]
write_json(r/'workloads.json',work)
