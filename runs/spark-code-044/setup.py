from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent;prior=r.with_name('spark-code-043')
work=json.loads((prior/'workloads.json').read_text())
work['validation']=work['test']
work['test']=[dict(id='r44-'+name,prompt=p,expected=v,check='exact' if isinstance(v,str) else 'json',max_tokens=128) for name,p,v in [
 ('stage','The packing record lists blue at station B, amber at station K, and green at station W. Return only the uppercase station letter for amber.','K'),
 ('levels','A gauge has four readings: 14, 23, 38, 59. Give only the JSON array [first increase, second increase, third increase] with the three numbers. No explanation or Markdown.',[9,15,21]),
 ('quote','The instruction card reads: Lift the cover. Align the notches. Close the cover. Copy exactly the sentence about the notches, including its final period.','Align the notches.'),
 ('parts','The three parts, in order, are V8, F1, and M6. Extract their numeric parts in the same order. Return only a JSON array of integers.',[8,1,6])]]
assert len({j['prompt'] for split in work.values() for j in split})==sum(map(len,work.values()))
write_json(r/'workloads.json',work)
(r/'primer.json').write_bytes((prior/'primer.json').read_bytes())
(r/'protocol.json').write_text((prior/'protocol.json').read_text().replace('"tail"','"window"'))
s=(prior/'run.py').read_text()
s=s.replace("'tail'","'window'").replace('-vs-tail','-vs-window').replace('tail_check','window_check').replace('rsi final expert rows','rsi shared expert L2 window')
s=s.replace("and 2<=x['kept']<=8","and x['bytes']==x['window_check']*5120*4")
s=s.replace('original_final_layer_rows','expert_rows').replace('checked_final_layer_calls','expert_calls')
s=s.replace("recommended='043'","recommended='044'").replace('final-prompt-expert-rows','shared-expert-l2-window')
(r/'run.py').write_text(s)
