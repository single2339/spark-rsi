import json
from pathlib import Path
r=Path(__file__).parent
d=json.loads(Path('runs/spark-code-015/workloads.json').read_text())
for split,label,lo,hi,description,words,main,spare,nums in [
 ('regression','q17',322,338,'The team dried the probe before placing it in the case.',12,'JV-432','EP-190',[817,430,521,676]),
 ('validation','v17',143,179,'The field engineer measured the outlet pressure twice and entered both readings in the inspection report.',21,'QD-216','KJ-780',[374,617,251,483]),
 ('test','t17',432,476,'The operator checked the water level after the pump stopped and wrote the time in the station log.',19,'VR-346','MH-742',[862,503,749,635])]:
    def item(kind,prompt,answer):
        return dict(id=label+'-'+kind,prompt=prompt,expected=answer,check='exact' if isinstance(answer,str) else 'numbers',max_tokens=192)
    d[split]=[
        item('sequence',f'List the integers from {lo} through {hi} inclusive that have the same parity as {lo}, in ascending order. Return only comma-separated numbers.',list(range(lo,hi+1,2))),
        item('text','Copy the following sentence exactly. Return only the sentence. '+description,description),
        item('sort','The four recorded samples were '+', '.join(map(str,nums))+'. List the values in increasing order, separated by commas only.',sorted(nums)),
        item('long','Each station used the same instrument to check the incoming supply. '*words+f'The primary gauge was {main}. Its spare was {spare}. Return only the code of the primary gauge.',main)]
old={t['prompt'] for p in Path('runs').glob('spark-code-*/workloads*.json') if p.parent!=r for sp in json.loads(p.read_text()).values() if isinstance(sp,list) for t in sp if isinstance(t,dict) and 'prompt' in t}
assert not {t['prompt'] for k in ['regression','validation','test'] for t in d[k]} & old
(r/'workloads.json').write_text(json.dumps(d,indent=2)+'\n')
