"""Estimate structural headroom from observed target costs. Never treat removed work as a speedup."""
import itertools,json,statistics
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
old=r.with_name('spark-code-034')
out={}
for split in ('train','independent'):
    budget=read(old/('service-'+split)/'result.json')['original_5x_budget_ms']
    base=read(old/'expert-comparison.json')[split]
    wall=base['means']['joint']
    ex=base['ranks']['head']['0']['exclusive_expert_phases_ms']
    diag=read(r/'attention'/split/'attention.json')['head']
    output=diag['wo_a']+diag['wo_b']
    inp=diag['q_a_and_kv']+diag['q_b_and_norm']
    layers={}
    for rank in ('head','worker'):
        logs=[json.loads(line) for line in (r/'attention'/split/(rank+'.log')).read_text().splitlines() if line.startswith('{') and '"phase_group"' in line]
        cumulative=[]
        for g in (2,3):
            rows=[x for x in logs if x['phase_group']==g]
            assert [x['layer'] for x in rows]==list(range(40))
            cumulative.append(list(itertools.accumulate(sum(x['ms']) for x in rows)))
        means=[statistics.mean(x) for x in zip(*cumulative)]
        layers[rank]=dict(first_layer_exceeding_whole_budget=next(i+1 for i,t in enumerate(means) if t>budget),
                         cumulative_ms=means)
    out[split]=dict(fivefold_budget_ms=budget,ideal_proposer_target_ms=wall,allocation_guard_ms=wall-budget,
                    output_projection_ms=output,input_projection_ms=inp,gate_up_ms=ex['gate_up'],
                    estimated_remaining_if_gate_and_output_free_ms=wall-ex['gate_up']-output,
                    estimated_remaining_if_gate_and_all_four_projection_phases_free_ms=wall-ex['gate_up']-output-inp,
                    layer_clock=layers)
write_json(r/'budget.json',dict(diagnostic_only=True,cases=out,note='Frozen known future IDs. Single earlier expert event pass and two later attention event passes are combined for approximate unchanged-path Amdahl estimates. No physical lower bound or measured gain is implied. Layer prefixes omit setup, readout, proposal, and HTTP.'))
