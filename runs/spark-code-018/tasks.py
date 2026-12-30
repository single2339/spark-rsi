import json
from pathlib import Path
r=Path(__file__).parent
d=json.loads(Path('runs/spark-code-015/workloads.json').read_text())
for split,label,lo,hi,description,words,main,spare,nums in [
 ('regression','q18',518,534,'The engineer closed the cover after checking the wiring.',12,'PL-885','CK-620',[931,323,724,568]),
 ('validation','v18',225,261,'The chemist labeled the control tube before moving the samples from the rack to the bath.',21,'WN-284','BD-198',[462,783,176,599]),
 ('test','t18',354,398,'The technician stopped the motor after the final reading and saved the measurements in the laboratory notebook.',19,'AQ-735','CP-290',[638,421,937,714])]:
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
