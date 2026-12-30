import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent;prior=r.with_name('spark-code-040')
w=json.loads((prior/'workloads.json').read_text());w['validation']=w['test']
w['test']=[dict(id='r41-'+i,prompt=p,expected=v,max_tokens=128,check='exact' if isinstance(v,str) else 'json') for i,p,v in [
 ('cabinet','The cabinet record lists bay 2 as zinc, bay 3 as cobalt, and bay 4 as copper. Give only the lowercase material in bay 3.','cobalt'),
 ('durations','A lab recorded durations of 37, 14 and 28 minutes for P, Q and R. Return only a JSON array of their letters from the shortest duration to the longest.',['Q','R','P']),
 ('extract','Log: A pulley squeaked. The eastern vent opened. The alarm cleared. Copy the complete sentence about ventilation exactly, including its punctuation.','The eastern vent opened.'),
 ('balance','Three tanks contain 84, 65, and 39 liters. Remove 17 liters from each tank. Return only a JSON array of the three remaining amounts, in that order.',[67,48,22])]]
assert len({t['prompt'] for data in w.values() for t in data})==sum(map(len,w.values()))
write_json(r/'workloads.json',w)
write_json(r/'primer.json',json.loads((prior/'primer.json').read_text()))
proto=json.loads((prior/'protocol.json').read_text())
proto['proposal']='proposal.json';proto['train_order']=[[('reuse' if a=='compact' else a) for a in trial] for trial in proto['train_order']]
proto['test_order']=[[('reuse' if a=='compact' else a) for a in trial] for trial in proto['test_order']]
write_json(r/'protocol.json',proto)
