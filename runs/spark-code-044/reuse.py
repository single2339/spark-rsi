"""Count compulsory expert trellis spans and possible repeated shared-projection spans on real routes."""
from collections import Counter,defaultdict
import base64,json,struct,re
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def route_rows(p):
    return [json.loads(l) for l in Path(p).open() if l.startswith('{"rsi_moe_layer"')]
observed=read(r/'devices.json')['nodes']
capacity=min(n['persisting_l2_bytes']['value'] for n in observed.values())
def projection_sizes(rank):
    rows=read(f'runs/spark-code-042/sample-{rank}.json')['rows']
    lengths={}
    for row in rows:
        match=re.match(r'layers\.(\d+)\.ffn\.(shared_experts|experts\.\d+)\.(w[123])\|.*\|tr$',row['key'])
        if match:
            key=(int(match[1]),match[2]=='shared_experts',match[3])
            assert lengths.setdefault(key,row['tensor_bytes'])==row['tensor_bytes']
    assert len(lengths)==40*2*3
    return lengths
lengths=projection_sizes(0)
assert lengths==projection_sizes(1)
profile=read('runs/spark-code-008/route-identity/measure/profile.json')
sizes=[list(n[0] for n in struct.iter_unpack('<Q',base64.b64decode(a['data']))) for a in profile['head'] if 'identity_sizes' in a]
assert len(sizes)==40
results={}
for case in ('train','transfer034','transfer039'):
    p=Path('runs/spark-code-041/identity')/case
    head=route_rows(p/'head.log');worker=route_rows(p/'worker.log');assert head==worker
    decode=defaultdict(list);prefill=defaultdict(list)
    for x in head:
        ids=list(struct.iter_unpack('<7i',base64.b64decode(x['pick'],validate=True)))
        assert all(row[-1]==384 and len(set(row))==7 for row in ids)
        (prefill if x['kind']==0 else decode)[x['rsi_moe_layer']].append(ids)
    assert all(len(v)==4 for v in prefill.values())
    layers=[];unique=extra=all_tiled=0
    for li in range(40):
        members=Counter(e for rows in prefill[li] for row in rows for e in row)
        assert len(sizes[li])==385
        def width(e,projection):return lengths[li,e==384,projection]
        assert all(sizes[li][e]==sum(width(e,j) for j in ('w1','w2','w3')) for e in members)
        unique+=sum(sizes[li][e] for e in members)
        all_tiled+=sum((width(e,'w1')+width(e,'w3'))*((v+63)//64)+width(e,'w2')*((v+31)//32) for e,v in members.items())
        count=members[384];length=width(384,'w1')
        possible=length*((count+63)//64-1)+width(384,'w2')*((count+31)//32-1)
        extra+=possible;layers.append(dict(layer=li,rows=count,shared_projection_bytes=length,hinted_repeat_bytes=possible))
    nw=len(decode[0]);assert all(len(v)==nw for v in decode.values())
    dec_unique=sum(sum(sizes[li][e] for e in {e for row in group for e in row}) for li,rounds in decode.items() for group in rounds)
    results[case]=dict(prefill_unique_bytes=unique,prefill_tile_bytes=all_tiled,prefill_hinted_repeat_bytes=extra,
    hinted_repeat_share=extra/all_tiled,decode_waves=nw,decode_per_wave_unique_bytes=dec_unique,
    max_persisting_bytes_carried_into_waves=capacity*nw,max_fraction_from_earlier_waves=capacity*nw/dec_unique,layers=layers)
write_json(r/'reuse.json',dict(cases=results,scope='Trellis bytes per rank. Each layer/expert is distinct and visited once per complete forward. The cross-wave bound grants a full maximum reservation at each wave entry, with zero replacement overhead. Within a wave only shared gate and down tile repeats are counted for the hint. These are logical spans, not DRAM counters or a time bound.'))
