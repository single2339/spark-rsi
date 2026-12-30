"""Freeze a diagnostic logit-margin threshold on training and apply it to independent positions."""
import json
from pathlib import Path
r=Path(__file__).parent
def get(name):
    def rows(role):
        return [json.loads(s) for s in (r/name/(role+'.log')).read_text().splitlines() if s.startswith('{"exit_depth"')]
    data=rows('head');assert data==rows('worker')
    gold={(x['slot'],x['offset']):x['token'] for x in data if x['exit_depth']==40}
    return {d:[(x['margin'],x['token']==gold[x['slot'],x['offset']]) for x in data if x['exit_depth']==d] for d in (4,8,16,24,32,36)}
train=get('train');test=get('transfer')
out={}
for d,values in train.items():
    thresholds=sorted({m for m,_ in values})
    def score(v,t):
        chosen=[ok for m,ok in v if m>=t]
        return dict(total=len(v),selected=len(chosen),correct=sum(chosen),precision=sum(chosen)/len(chosen) if chosen else None)
    # Descriptive screen: at least ten independent positions in training would be too strong a claim,
    # since adjacent tokens are correlated. This simply requires ten observed positions.
    eligible=[t for t in thresholds if (s:=score(values,t))['selected']>=10 and s['precision']>=0.9]
    if eligible:
        t=min(eligible);out[d]=dict(margin=t,train=score(values,t),transfer=score(test[d],t))
    else:out[d]=None
(r/'confidence.json').write_text(json.dumps(out,indent=2)+'\n')
