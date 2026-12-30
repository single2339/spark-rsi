"""Retrospective fixed-footprint drafter diagnostic on the captured two-rank training route."""
import base64,collections,json,math,struct
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
root=Path('runs/spark-code-008/route-identity/measure')
data=json.loads((root/'profile.json').read_text())
def parse(events):
    sizes={};rounds=[]
    for row in events:
        if 'identity_sizes' in row:
            sizes[row['identity_sizes']]=[x for x, in struct.iter_unpack('<Q',base64.b64decode(row['data'],validate=True))]
        if 'identity_rows' in row:
            rounds.append((list(struct.iter_unpack('<qqq',base64.b64decode(row['identity_rows'],validate=True))),{}))
        if 'identity_picks' in row:
            rounds[-1][1][row['identity_picks']]=list(struct.iter_unpack('<7i',base64.b64decode(row['data'],validate=True)))
    return sizes,rounds
sizes,rounds=parse(data['head']);assert (sizes,rounds)==parse(data['worker'])
assert len(rounds)==13 and len(sizes)==40
if __name__ == "__main__":
    results={}
    for fraction in (1,.75,.5,.25):
        selected=kept=row_layers=incomplete=routes=missing=rows=changed_any=0;out=[]
        for inputs,layers in rounds:
            changed=[False]*len(inputs)
            for li,picks in sorted(layers.items()):
                assert len(picks)==len(inputs) and all(len(set(p))==7 and 384 in p for p in picks)
                counts=collections.Counter(i for p in picks for i in p if i!=384)
                assert len({sizes[li][i] for i in counts})==1
                ordered=sorted(counts,key=lambda i:(-counts[i],i))
                retained={384,*ordered[:math.ceil(fraction*len(ordered))]}
                all_ids={384,*ordered}
                selected+=sum(sizes[li][i] for i in all_ids);kept+=sum(sizes[li][i] for i in retained)
                for j,p in enumerate(picks):
                    excluded=len(set(p)-retained)
                    row_layers+=1;incomplete+=bool(excluded);changed[j]|=bool(excluded)
                    routes+=6;missing+=excluded
            rows+=len(inputs);changed_any+=sum(changed)
            out.append(dict(rows=len(inputs),rows_missing_experts_any_layer=sum(changed)))
        results[str(fraction)]=dict(full_bytes=selected,draft_bytes=kept,byte_saving=1-kept/selected,
                row_layers=row_layers,incomplete_row_layers=incomplete,routed_assignments=routes,dropped_assignments=missing,
                input_rows=rows,rows_with_omitted_experts=changed_any,per_round=out)
    assert results['1']['full_bytes']==119150346240 and results['1']['rows_with_omitted_experts']==0
    write_json(r/'expert-budget.json',dict(source='Archived TP2 training trace with 13 verification rounds and exact rank agreement. For each layer/round retain the shared expert and the most frequently used fraction of active routed experts. Retrospective ranking from actual routes. Logical weights only, assumes unchanged routing. Does not measure logits, acceptance or speed.',fractions=results))
    print([(k,x['byte_saving'],x['incomplete_row_layers'],x['rows_with_omitted_experts']) for k,x in results.items()])
