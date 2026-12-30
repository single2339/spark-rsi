"""Compare per-token expert routes on two physical TP ranks against the frozen joint replay."""
import base64
import json
import struct
import sys
from pathlib import Path
from spark_rsi.evolve import write_json

sys.path.insert(0,'runs/spark-code-019/prefix')
from driver import replay

root=Path(__file__).parent
def read(path):
    return json.loads(Path(path).read_text())

training=read('runs/spark-code-032/wide/train-protocol.json')
cases={
    'train': (training['requests'][:4],'runs/spark-code-034/joint/train/result.json'),
    'independent034': (read('runs/spark-code-034/independent-input.json'),'runs/spark-code-034/joint/independent/result.json'),
    'independent039': (read(root.parent/'independent-input.json'),root.parent/'joint/independent/result.json'),
}
def run():
    binary=read(root/'trace-build.json')['sha256']
    requests=[]
    for i,(original,_) in enumerate(cases.values()):
        changed=next(j for j,q in enumerate(original) if len(q['oracle'])>=5)
        for g in (2*i,2*i+1):
            for j,q in enumerate(original):
                assert q['oracle'][-1]==1 and 1 not in q['oracle'][:-1]
                assert q['prompt'][-1]==128822 and q['prompt'].count(128822)==1
                seq=q['oracle'][:-1].copy()
                if g%2 and j==changed:seq[2]=18 if seq[2]==17 else 17
                requests.append(dict(name=f'g{g}-q{j}',prompt=q['prompt']+seq,max_tokens=1))
    write_json(root/'protocol.json',dict(binary=binary,profile=training['profile'],requests=requests))
    out=root/'capture'
    if not (out/'final-health.json').exists():
        replay(read('domains/spark/engine-config.json'),training['profile'],binary,requests,out)
    def events(rank):
        return [json.loads(l) for l in (out/(rank+'.log')).read_text().splitlines() if l.startswith('{')]
    head,worker=map(events,('head','worker'))
    for key in ('joint_group','prefix_group','joint_layer'):
        assert [x for x in head if key in x]==[x for x in worker if key in x],key
    actual={(x['joint_group'],x['stream']):[t for t, in struct.iter_unpack('<I',base64.b64decode(x['tokens'],validate=True))]
            for x in head if 'joint_group' in x}
    assert len(actual)==24
    routes={(x['prefix_group'],x['layer'],x['request']):list(struct.iter_unpack('<7i',base64.b64decode(x['picks'],validate=True)))
            for x in head if 'prefix_group' in x}
    layers=[x for x in head if 'joint_layer' in x]
    assert len(routes)==480 and len(layers)==120
    replies={x['name']:x for x in head if 'reply'in x}
    assert len(replies)==24
    for i,(name,(original,archive)) in enumerate(cases.items()):
        ref=read(archive)['ranks']['head']['masks']
        changed=next(j for j,q in enumerate(original) if len(q['oracle'])>=5)
        for j,q in enumerate(original):
            gold=q['oracle']
            for g in (2*i,2*i+1):
                pred=actual[g,j]
                assert len(pred)==len(gold)
                if g%2 and j==changed:
                    proposed=requests[4*g+j]['prompt'][len(q['prompt']):]
                    assert pred[:3]==gold[:3] and next(k for k,(a,b) in enumerate(zip(pred,proposed)) if a!=b)==2
                else:
                    assert pred==gold
                    reply=replies[f'g{g}-q{j}']
                    assert reply['reason']=='stop' and reply['reply']==[1]
        for li,record in enumerate(layers[40*i:40*i+40]):
            masks=[int.from_bytes(base64.b64decode(record[k],validate=True),'little') for k in ('prompt','future')]
            assert record['joint_layer']==li and masks==ref[str(li)]
            union=0
            for j,q in enumerate(original):
                tokens=routes[2*i,li,j]
                assert len(tokens)==len(q['oracle'])-1
                for row in tokens:
                    assert len(set(row))==7 and 384 in row and all(0<=e<=384 for e in row)
                    for e in row:union|=1<<e
            assert union==masks[1]
    write_json(root/'quality.json',dict(rank_agreement=True,oracle_responses_checked=21,negative_controls=3,
              corruption_first_rejected=2,archived_layer_masks_matched=120))
if __name__=='__main__':
    run()
