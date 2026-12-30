"""Offline proposal experiment. Only prefix and DSpark predictions enter the two policies."""
from collections import Counter,defaultdict
from pathlib import Path
import base64,json,struct
root=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
p=Path('runs/spark-code-009/wide-draft/measure')
raw=read(p/'profile.json')
tasks=read(p/'protocol.json')['requests']
replies={x['name']:x['reply'] for x in raw['head'] if 'reply' in x}

def extend(context,draft,allow_replace):
    # Anchor candidates occur in visible history. A predicted prefix can identify
    # an existing span even when the current context ends with a different suffix.
    best=None
    for j in (range(1,len(draft)+1) if allow_replace else [len(draft)]):
        tail=(context[-32:]+draft[:j])[-32:]
        for end in range(3,len(context)):
            if context[end-1]!=tail[-1]:
                continue
            n=1
            while n<min(len(tail),end) and context[end-1-n]==tail[-1-n]:
                n+=1
            if n>=3 and (best is None or (n,j,end)>best):
                best=n,j,end
    if best is None:return draft
    _,j,end=best
    candidate=draft[:j]+context[end:end+24-j]
    return candidate if len(candidate)>len(draft) else draft

def matched(draft,answer):
    return next((i for i,(a,b) in enumerate(zip(draft,answer)) if a!=b),min(len(draft),len(answer)))

if __name__ == "__main__":
    obs={key:[] for key in ('width8','extend_after_eight','allow_early_handoff','native','native_handoff','native_handoff_at_12')}
    records=lambda role:[x for x in raw[role] if x.get('wide_draft')==8]
    for a,b in zip(records('head'),records('worker'),strict=True):
        assert a['predicted']==b['predicted'] and a['anchor']==b['anchor'] and a['slot']==b['slot']
        task=tasks[a['slot']]
        gold=task['prompt']+replies[task['name']]
        past=gold[:a['anchor']+1]
        assert past[-1]==a['id']
        draft=[v for v, in struct.iter_unpack('<q',base64.b64decode(a['predicted']))]
        assert len(draft)==8
        # Gold after anchor is used only for scoring these immutable proposals.
        proposals={'width8':draft,'extend_after_eight':extend(past,draft,False),'allow_early_handoff':extend(past,draft,True)}
        native=[v for v, in struct.iter_unpack('<q',base64.b64decode(a['original']))]
        assert a['original']==b['original']
        available=extend(past,native,True)
        proposals.update(native=native,native_handoff=available,native_handoff_at_12=available[:12])
        for key,guess in proposals.items():
            obs[key].append(dict(slot=a['slot'],anchor=a['anchor'],request=task['name'],length=len(guess),
                                changed=guess!=(native if key.startswith('native') else draft),matches=matched(guess,gold[len(past):])))
    summary={}
    for key,rows in obs.items():
        assert len(rows)==36
        summary[key]=dict(starts=len(rows),changed=sum(x['changed'] for x in rows),matches=sum(x['matches'] for x in rows),
                          exceeds_eight=sum(x['matches']>8 for x in rows),max_match=max(x['matches'] for x in rows),
                          by_request={q['name']:sum(x['matches'] for x in rows if x['request']==q['name']) for q in tasks})
    (root/'copy-extension.json').write_text(json.dumps(dict(summary=summary,samples=obs),indent=2)+'\n')
    print(summary)
