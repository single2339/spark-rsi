from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent;prior=r.with_name('spark-code-044')
work=json.loads((prior/'workloads.json').read_text())
work['validation']=work['test']
work['test']=[dict(id='r45-'+name,prompt=p,expected=v,check='exact' if isinstance(v,str) else 'json',max_tokens=128) for name,p,v in [
 ('shelf','Shelf Q holds paper, shelf V holds chalk, and shelf G holds wire. Which shelf holds chalk? Reply with only the uppercase shelf letter.','V'),
 ('pairs','Four measured positions are 10, 17, 29, 46. Give only the JSON array [first increase, second increase, third increase] with the three numbers. No explanation or Markdown.',[7,12,17]),
 ('line','The log reads: Clear the tray. Check the valve. Refit the lid. Copy exactly the sentence that mentions the valve, including its final period.','Check the valve.'),
 ('cards','Cards S7, T4, and K9 appear in that order. Return only a JSON array of their three numbers, in that order.',[7,4,9])]]
assert len({j['prompt'] for split in work.values() for j in split})==sum(map(len,work.values()))
write_json(r/'workloads.json',work)
(r/'primer.json').write_bytes((prior/'primer.json').read_bytes())
(r/'protocol.json').write_text((prior/'protocol.json').read_text().replace('"window"','"tiles"'))
s=(prior/'run.py').read_text().replace("'window'","'tiles'").replace('-vs-window','-vs-tiles').replace('window_check','tiles_check').replace('rsi shared expert L2 window','rsi exact expert tiles').replace("recommended='044'","recommended='045'").replace('shared-expert-l2-window','exact-prompt-expert-tiles')
(r/'run.py').write_text(s)
