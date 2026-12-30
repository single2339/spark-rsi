"""Compute safe lower bounds on distinct payload bytes and estimate global repetition by content sampling."""
from pathlib import Path
import json,struct,base64
from spark_rsi.evolve import write_json
r=Path(__file__).parent
def read(p):return json.loads(p.read_text())
service=read(r.parent/'final.json')['independent']['test']['original-vs-035']['rps']['original']
budget=4000/(5*service)
mask=read(r/'masks.json');src=read(Path('runs/spark-code-008/route-identity/measure/profile.json'))['head']
sizes={v['identity_sizes']:[x[0] for x in struct.iter_unpack('<Q',base64.b64decode(v['data']))] for v in src if 'identity_sizes'in v}
total=sum(sum(sizes[row['layer']][e] for e in row['experts']) for row in mask)
prompt=sum(sum(sizes[row['layer']][e] for e in row['prompt_experts']) for row in mask)
records=[]
dense=read(Path('runs/spark-code-040/scan/result.json'))['ranks']
for rank,label in enumerate(('head','worker')):
    rows=[json.loads(l) for l in (r/f'scan-{rank}.jsonl').read_text().splitlines()]
    assert len(rows)==41 and [v['layer'] for v in rows[:-1]]==list(range(40))
    final=rows[-1]
    assert total==final['total_bytes']==sum(v['bytes'] for v in rows[:-1])
    other=dense[label]['train']['joint']['partial_dense_and_vocab_bytes']
    report={}
    for width in (16,32):
        local=sum(v['fp'+str(width)] for v in rows[:-1])*width
        global_bytes=final['global_fp'+str(width)]*width
        distinct=global_bytes//width
        index_bits=(distinct-1).bit_length()
        index_bytes=(index_bits*(total//width)+7)//8
        sample=final['sample'+str(width)]
        sample_n=sum(n for n,d in sample);sample_d=sum(d for n,d in sample)
        assert 0<global_bytes<=total and 0<local<=total and 0<sample_d<=sample_n
        report[width]=dict(layer_distinct_bytes_at_least=local,global_distinct_bytes_at_least=global_bytes,
              layer_max_fraction_saved=1-local/total,global_max_fraction_saved=1-global_bytes/total,
              global_fixed_index_bits_at_least=index_bits,global_fixed_index_bytes_at_least=index_bytes,
              global_indexed_ideal_ms=max(0,global_bytes+index_bytes+other-128*2**20)/273e6,
              sampled_occurrences=sample_n,sampled_distinct=sample_d,observed_duplicate_fraction=1-sample_d/sample_n,
              sampled_buckets=sample)
    records.append(dict(rank=label,scanned_expert_bytes=total,prompt_expert_bytes=prompt,partial_dense_and_vocab_bytes=other,
        minimum_expert_saving_fraction_for_budget=max(0,1-(budget*273e6+128*2**20-other)/total),
        direct_read_ideal_ms=max(0,total+other-128*2**20)/273e6,
        dict16_layer_ideal_ms=max(0,report[16]['layer_distinct_bytes_at_least']+other-128*2**20)/273e6,
        dict16_global_ideal_ms=max(0,report[16]['global_distinct_bytes_at_least']+other-128*2**20)/273e6,blocks=report))
write_json(r/'result.json',dict(independent_original_rps=service,complete_fivefold_four_request_budget_ms=budget,
    ranks=records,scope='Cold four-request target joint verification with true continuations for a feasibility check, actual two-rank route masks and both real weight files. Per-layer and whole-rank distinct fingerprint counts lower-bound distinct equal-size aligned byte strings with no statistical assumption. Content-sampled full bytes estimate repeats and record actual matches. Timing formula grants 128 MiB free per rank, peak 273 GB/s, no compute or dictionary indices, and uses only five dense projection families plus vocabulary head. It is an optimistic traffic model for this data representation, not measured HTTP or a bound on all algorithms. The separate global_indexed estimate charges one bit-packed fixed-width ID for each input block with a single dictionary per rank; it does not apply to literal/reference hybrids, implicit IDs, or entropy-coded indices.'))
