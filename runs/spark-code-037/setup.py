import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
w=read(r.with_name('spark-code-036')/'workloads.json')
w['validation']=w['test']
w['test']=[dict(id='r37-'+k,prompt=p,expected=a,check='exact' if isinstance(a,str) else 'json',max_tokens=128) for k,p,a in [
('switch','A desk instrument has a copper switch on the front and a silver switch at the rear. Which metal is the rear switch? Reply only with its name in lowercase.','silver'),
('sums','Measurements were recorded in pairs: 12 and 9, 18 and 7, 11 and 15. Return only a JSON array of the sums of the three pairs, in order.',[21,25,26]),
('card','Read the work card: Set the timer. Seal the jar. Label the box. Copy the complete sentence about the jar, with its period.','Seal the jar.'),
('sort','Lab records show that lot T took 17 minutes, lot U took 23 minutes and lot V took 12 minutes. Return only a JSON array of the lot letters, fastest first.',['V','T','U'])]]
write_json(r/'workloads.json',w)
write_json(r/'protocol.json',dict(parent='Winner of 035 versus 036 ordinary service gates',decision='Only test 037 once recommended parent has been frozen. No packed copies, same model and kernel reduction, normal greedy responses and four paired repeats per gate.'))
