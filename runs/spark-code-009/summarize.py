import base64,json,statistics,struct
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent;out=r/'replay'
def read(p):return json.loads(Path(p).read_text())
raw=read(out/'profile.json')
old=read('runs/spark-code-008/route-identity/measure/profile.json')
assert {x['name']:x['reply'] for x in raw['head'] if 'reply' in x}=={x['name']:x['reply'] for x in old['head'] if 'reply' in x}
def extract(items,key):return [x for x in items if key in x]
access=extract(raw['head'],'prefill_access')
assert access==extract(raw['worker'],'prefill_access')
assert [a['prefill_access'] for a in access]==list(range(40))
assert all(a['group']==4 and sum(a['bins'])==a['unique'] for a in access)
pre={a['prefill_access']:{j for j in range(385) if (int.from_bytes(base64.b64decode(a['mask']),'little')>>j)&1} for a in access}
sizes={v['identity_sizes']:struct.unpack('<385Q',base64.b64decode(v['data'])) for v in extract(old['head'],'identity_sizes')}
def cost(l,ss):return sum(sizes[l][j] for j in ss)
for a in access:
    l=a['prefill_access'];assert cost(l,pre[l])==a['bytes']
# Ignore rows after the first draft mismatch in each stream's actual verification window.
req=read('runs/spark-code-008/route-identity/measure/protocol.json')['requests']
reply={x['name']:x['reply'] for x in old['head'] if 'reply' in x}
seq=[x['prompt']+reply[x['name']] for x in req]
dec={l:set() for l in range(40)}
for x in old['head']:
    if 'identity_rows' in x:
        seen={};valid=[]
        for stream,pos,token in struct.iter_unpack('<qqq',base64.b64decode(x['identity_rows'])):
            seen[stream]=seen.get(stream,True) and pos<len(seq[stream]) and seq[stream][pos]==token
            valid.append(seen[stream])
    if 'identity_picks' in x:
        for allowed,ids in zip(valid,struct.iter_unpack('<7i',base64.b64decode(x['data'])),strict=True):
            if allowed:dec[x['identity_picks']].update(ids)
summary=dict(prefill_GB=sum(a['bytes'] for a in access)/1e9,decode_unique_GB=sum(cost(l,ds) for l,ds in dec.items())/1e9,
             union_GB=sum(cost(l,pre[l]|dec[l]) for l in pre)/1e9,all_GB=sum(map(sum,sizes.values()))/1e9,
             rows_by_layer=[a['rows'] for a in access],active_experts=sum(a['unique'] for a in access),
             routed_row_histogram=[sum(a['bins'][i] for a in access) for i in range(5)],ranks={})
for rank,rs in raw.items():
    data=extract(rs,'down_replay');assert len(data)==240
    assert all(v['nonfinite']==0 and v['ms']>0 and v['words']==access[v['down_replay']]['rows']*5120 for v in data)
    assert all(v['different']==0 for v in data if v['kb']==0)
    totals={}
    for kb in (0,2,6):
        rr=[v for v in data if v['kb']==kb]
        totals[str(kb)]={'ms':sum(v['ms'] for v in rr)/2,'words':sum(v['words'] for v in rr)//2,'different':sum(v['different'] for v in rr)//2,
                         'max_abs':max(v['max_abs'] for v in rr),'nonfinite':sum(v['nonfinite'] for v in rr)}
    summary['ranks'][rank]=totals
write_json(out/'summary.json',summary)
print(summary)
