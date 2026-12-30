import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
d=json.loads((r.with_name('spark-code-035')/'workloads.json').read_text())
for split,cases in {'validation':[
('tray','The tray log lists moss in tray F and thyme in tray H. Which tray holds thyme? Answer only with the uppercase tray letter.','H'),
('units','The four recorded counts are 8, 13, 21 and 34. Return only a JSON array of the successive increases.',[5,8,13]),
('clause','Copy exactly the second sentence, including punctuation: Clean the window. Close the cover. Record the reading.','Close the cover.'),
('bins','Bin A holds 18 mL, B holds 11 mL, C holds 17 mL. Return only a JSON array of the bin labels in ascending order of volume.',['B','C','A'])],
'test':[
('glass','A reference vial is clear. The field vial is green. Which colour is the field vial? Return only the lowercase colour word.','green'),
('pairs','A tray has samples P, Q, R with masses 26, 35, 29 g. Return only a JSON array of their labels from greatest mass to least.',['Q','R','P']),
('instruction','The written steps are: Weigh the paper. Fold the paper. Store the paper. Copy the second step exactly, including its final period.','Fold the paper.'),
('loss','Three trials started with 28, 36, and 42 g. Their final masses were 24, 29 and 33 g, respectively. Return only a JSON array of the mass losses in order.',[4,7,9]) ]}.items():
 d[split]=[dict(id='r36-'+k,prompt=p,expected=a,max_tokens=128,check='exact' if isinstance(a,str) else 'json') for k,p,a in cases]
write_json(r/'workloads.json',d)
write_json(r/'protocol.json',dict(parent='035',gate='Four FIFO requests, four interleaved pairs per split, exact ordinary full answers, positive paired mean on training, validation and fresh independent test. Restore the original containers.',candidate='Run the two attention output projections together across real prompt rows, retain each request causal attention and KV.'))
