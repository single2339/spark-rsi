from pathlib import Path
import json
from spark_rsi.evolve import write_json
r=Path(__file__).parent
prev=r.with_name('spark-code-038')
read=lambda p:json.loads(p.read_text())
w=read(prev/'workloads.json')
w['validation']=w['test']
w['test']=[dict(id='r39-'+k,prompt=p,expected=v,check='exact' if isinstance(v,str) else 'json',max_tokens=128) for k,p,v in [
 ('plate','A switchboard has an amber plate beside the upper socket and a violet plate beside the lower socket. Give only the lower plate color as one lowercase word, without punctuation.','violet'),
 ('lengths','A technician recorded three start-end pairs, in millimeters: (21, 34), (35, 52), and (46, 75). Return only a JSON array of the three lengths, end minus start, in that order.',[13,17,29]),
 ('note','Here is a short packing note: Pad the corners. Wrap the lens. Fold the cover. Copy only the sentence mentioning the lens, including its final period.','Wrap the lens.'),
 ('rack','A test rack holds panel K at position 8, panel M at position 3 and panel N at position 6. Return only a JSON array of the panel letters in increasing order of position.',['M','N','K'])]]
assert len({t['prompt'] for g in w.values() for t in g})==sum(map(len,w.values()))
write_json(r/'workloads.json',w)
write_json(r/'primer.json',read(prev/'primer.json'))
p=read(prev/'protocol.json')
orders=lambda s:[[{'serial':'copy','parallel':'stride'}.get(x,x) for x in row] for row in p[s]]
write_json(r/'protocol.json',dict(parent='035',next_proposal='../spark-code-038/revised-proposal.json',primary='Rank-strided single AllGather compared with 035. Explicit-copy control also eligible if selected from training before the fresh test. Preserve exact output and mixed-temperature sampling.',train_order=orders('train_order'),test_order=orders('test_order'),repeats=4,decision='Select the highest positive train paired mean versus 035 among train-eligible arms. Freeze it before evaluating validation and independent gates. No substitution using test outcomes.'))
