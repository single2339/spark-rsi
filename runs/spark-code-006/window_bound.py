"""Optimistic single-stream verification bound for the current five learned drafts plus same-request suffix copies."""
import json,math
from pathlib import Path
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
p=read(r/'patched-24/protocol.json')
d=read(r/'patched-24/profile.json')
ref=read('runs/spark-code-005/train/profile.json')
out={}
for req in p['requests']:
 row=next(x for x in d['head'] if x.get('name')==req['name'] and 'reply' in x)
 old=next(x for x in ref['head'] if x.get('name')==req['name'] and 'reply' in x)
 reply=row['reply'];prompt=req['prompt']
 assert reply==old['reply']
 # First token is already drawn from prompt logits. Each later verify may emit a correct draft prefix plus a target token.
 steps=[math.inf]*(len(reply)+1);steps[1]=0
 copy=[]
 for i in range(1,len(reply)):
  context=prompt+reply[:i]
  best=0
  for j in range(4,len(context)):
   if context[j-4:j]!=context[-4:]:continue
   n=0
   while n<min(len(context)-j,len(reply)-i,64) and context[j+n]==reply[i+n]:
    n+=1
   best=max(best,n)
  copy.append(best)
  width=max(5,best)+1
  for end in range(i+1,min(len(reply),i+width)+1):steps[end]=min(steps[end],steps[i]+1)
 out[req['name']]=dict(tokens=len(reply),actual_rounds16=old['rounds'],actual_rounds24=row['rounds'],perfect_five_draft_rounds=math.ceil((len(reply)-1)/6),optimistic_rounds_with_long_copy=steps[-1],longest_correct_copy=max(copy,default=0))
(r/'window-bound.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
