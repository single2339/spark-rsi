import json
from pathlib import Path
r=Path(__file__).parent
d=json.loads(Path('runs/spark-code-015/workloads.json').read_text())
for split,label,lo,hi,description,words,main,spare,nums in [
 ('regression','q19',578,594,'The engineer inspected the relay before sealing the cabinet.',12,'MV-715','CK-620',[631,273,924,487]),
 ('validation','v19',265,301,'The chemist recorded the final sample temperature before switching off the water bath.',21,'BS-624','BD-198',[743,328,214,689]),
 ('test','t19',436,480,'The technician recorded the final pressure and placed the calibration gauge in its storage case.',19,'SK-386','CP-290',[584,873,245,619])]:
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
