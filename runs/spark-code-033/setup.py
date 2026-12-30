import json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
d=json.loads((r.with_name('spark-code-032')/'workloads.json').read_text())
def tasks(s,items):
    return [dict(id='r33-'+s+'-'+k,prompt=p,check='exact' if isinstance(a,str) else 'json',expected=a,max_tokens=128) for k,p,a in items]
d['validation']=tasks('v',[
 ('plate','The label on the small plate reads amber. The label on the large plate reads silver. Give only the label on the large plate, in lowercase.','silver'),
 ('mass','The mass readings for samples A, B, C are 18, 11, 24 respectively. Give just a JSON array of their labels, from lightest to heaviest.',['B','A','C']),
 ('log','The checklist reads: Close the lid. Press the green switch. Record the time. Copy only the sentence about the switch, including punctuation.','Press the green switch.'),
 ('sum','Return a JSON array containing 9 plus 4, 5 plus 3, and 8 plus 9, in that order. Give just the array.',[13,8,17])])
d['test']=tasks('t',[
 ('wire','Sensor notes: the red wire feeds the fan, the white wire feeds the lamp, the blue wire feeds the scale. Which wire feeds the lamp? Answer with just the lowercase colour word.','white'),
 ('pulse','A sensor counted 18, 23, 21 and 28 pulses in consecutive windows. Return only a JSON array of the three signed changes between consecutive windows.',[5,-2,7]),
 ('vial','The log reads: The first vial leaked. The second vial was sealed. The final vial was empty. Copy exactly the sentence about the final vial, including punctuation.','The final vial was empty.'),
 ('length','Lengths for rods X, Y, and Z are 47, 31, and 52 mm. Return only a JSON array of their labels ordered from longest to shortest.',['Z','X','Y'])])
write_json(r/'workloads.json',d)
write_json(r/'protocol.json',dict(parent='023',candidate='Use a single ordinary wq_b EXL3 operation for consecutive prompt chunks whose combined rows fit 128, retaining separate causal/KV state. Production RMSNorm produces contiguous inputs and RoPE consumes its own output slice.',gate='Use frozen service tasks, four paired FIFO requests and four repetitions per split. Quality and SLO must pass; accept strictly positive paired mean on each split. Audit against deployed original and direct parent regardless of outcome.'))
