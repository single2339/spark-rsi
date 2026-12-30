import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
tasks=json.loads((r.with_name('spark-code-028')/'workloads.json').read_text())
tasks['validation']=tasks['test']
tasks['test']=[dict(id=i,prompt=p,expected=a,check='exact' if isinstance(a,str) else 'json',max_tokens=128) for i,p,a in [
('r29-flux','Measured fluxes were 41 for moss, 22 for cumin, 31 for flax and 19 for clove. Return only a JSON array naming the two lowest-flux samples, lower first.', ['clove','cumin']),
('r29-drift','Lab notes: The bath was filled in the morning. The baseline drifted when the lid opened. The sample remained clear. Copy exactly the sentence that identifies the cause of baseline drift. Include punctuation.', 'The baseline drifted when the lid opened.'),
('r29-pair','Culture W grew in broth at 15 C, X in gel at 15 C, Y in gel at 22 C. Which pair isolates temperature at fixed medium? Return only their labels in alphabetical order as a JSON array.', ['X','Y']),
('r29-delta','Initial counts on plates A through D were 13, 22, 9 and 30. Final counts were 17, 29, 12 and 35. Return only a JSON array of increases, in plate order.',[4,7,3,5])
]]
write_json(r/'workloads.json',tasks)
