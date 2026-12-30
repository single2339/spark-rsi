import json
from pathlib import Path
r=Path(__file__).parent
d=json.loads(Path('runs/spark-code-015/workloads.json').read_text())
for split,label,lo,hi,description,words,main,spare,nums in [
 ('regression','q20',726,742,'The engineer tightened the brass fitting before testing the pump.',12,'CU-531','CK-620',[548,687,239,491]),
 ('validation','v20',348,384,'The chemist rinsed the glass flask before returning it to the drying rack.',21,'VB-592','BD-198',[843,427,103,756]),
 ('test','t20',474,518,'The technician replaced the copper seal before reading the gauge and recording the final pressure.',19,'ZG-821','CP-290',[791,362,528,417])]:
    def item(kind,prompt,answer):
        return dict(id=label+'-'+kind,prompt=prompt,expected=answer,check='exact' if isinstance(answer,str) else 'numbers',max_tokens=192)
    d[split]=[
        item('sequence',f'List the integers from {lo} through {hi} inclusive that have the same parity as {lo}, in ascending order. Return only comma-separated numbers.',list(range(lo,hi+1,2))),
        item('text','Copy the following sentence exactly. Return only the sentence. '+description,description),
        item('sort','The four recorded samples were '+', '.join(map(str,nums))+'. List the values in increasing order, separated by commas only.',sorted(nums)),
        item('long','Every technician inspected the inlet valve before each pressure measurement. '*words+f'The primary gauge was {main}. Its spare was {spare}. Return only the code of the primary gauge.',main)]
old={t['prompt'] for p in Path('runs').glob('spark-code-*/workloads*.json') if p.parent!=r for sp in json.loads(p.read_text()).values() if isinstance(sp,list) for t in sp if isinstance(t,dict) and 'prompt' in t}
assert not {t['prompt'] for k in ['regression','validation','test'] for t in d[k]} & old
(r/'workloads.json').write_text(json.dumps(d,indent=2)+'\n')
