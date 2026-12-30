import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
prev=r.with_name('spark-code-039')
w=json.loads((prev/'workloads.json').read_text())
w['validation']=w['test']
w['test']=[dict(id='r40-'+k,prompt=p,expected=v,check='exact' if isinstance(v,str) else 'json',max_tokens=128) for k,p,v in [
('envelope','The inventory card says envelope P is mauve, envelope Q is amber, and envelope R is olive. Give only the lowercase color of envelope P.','mauve'),
('bins','A store has bins H, T and Y holding 13, 27 and 21 screws. Return only a JSON array of the three bin letters in ascending order of screw count.',['H','Y','T']),
('copy','Field notes: The latch clicked. The brass dial spun. The screen lit up. Copy only the sentence about the dial, preserving its punctuation.','The brass dial spun.'),
('mileage','Three meter readings went from 18 to 41, from 32 to 50, and from 57 to 85. Return only a JSON array of the three increases in that order.',[23,18,28])]]
assert len({j['prompt'] for v in w.values() for j in v})==sum(map(len,w.values()))
write_json(r/'workloads.json',w)
write_json(r/'primer.json',json.loads((prev/'primer.json').read_text()))
write_json(r/'protocol.json',dict(parent='035',proposal='../spark-code-039/bounded-proposal.json',train_order=[['035','compact'],['compact','035'],['compact','035'],['035','compact']],test_order=[['035','original','compact'],['compact','035','original'],['original','compact','035'],['compact','original','035']],floor=0,metric='paired mean goodput gain, strict positive over parent on train, validation and independent, exact full signatures and regression. Also require positive independent versus deployed.'))
