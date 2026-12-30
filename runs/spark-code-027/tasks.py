from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
tasks=json.loads(Path('runs/spark-code-026/workloads.json').read_text())
tasks['validation']=tasks['test']
tasks['test']=[dict(id=i,prompt=p,expected=a,check='exact' if isinstance(a,str) else 'json',max_tokens=128) for i,p,a in [
('r27-rank','In a flow test, flows were 24 for indigo, 18 for pearl, 13 for peach, and 20 for olive. Return ONLY the names of the two lowest-flow samples as a JSON array, smallest first. No Markdown.',['peach','pearl']),
('r27-trigger','Observations: The stand was level at setup. Vibration increased when the belt slipped. The motor stopped at night. Copy exactly the sentence reporting a change in vibration and its trigger. Return only that sentence, including punctuation.','Vibration increased when the belt slipped.'),
('r27-control','Sample A was tested in water at 4 C, B in oil at 4 C, and C in oil at 8 C. Which two isolate the effect of liquid at a fixed temperature? Return ONLY their single-letter labels as a JSON array in alphabetical order.',['A','B']),
('r27-count','Four plots had 6, 12, 18 and 21 seedlings. After a week they had 11, 15, 26 and 25. Return ONLY the four increases as a JSON array of integers in plot order. No explanation.',[5,3,8,4])
]]
write_json(r/'workloads.json',tasks)
