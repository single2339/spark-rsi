"""Compare measured target costs and materialized route overlap at the trained configuration."""
import json, statistics
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
budget=read('runs/spark-code-033/cut-floor-wide-routes.json')['budget_ms']
split=read('runs/spark-code-033/route-wide/train/result.json')
wide=read('runs/spark-code-032/wide/train/result.json')['means']['48']['whole_ms']
obs={}
for name in ('train','independent'):
    v=read(r/'joint'/name/'result.json'); ranks=v['ranks'];traffic=v['expert_bytes_per_rank']
    assert traffic['union']==traffic['prompt']+traffic['future']-traffic['common']
    series={rank:[t for t in d['timing'][2:10]] for rank,d in ranks.items()}
    means={k:statistics.mean(max(s[i]['full_ns'] for s in series.values()) for i in range(8) if series['head'][i]['tile']==k)/1e6 for k in (1,16)}
    legal=[k for k in (1,16) if not v['clean_mismatches'][str(k)]]
    obs[name]=dict(target_ms=means,bit_exact_reply_variants=legal,expert_bytes=traffic,
                   wrong_proposal_rejected_at=v['first_rejected'],negative_control_pass=v['negative_control_pass'],
                   clean_answers=v['complete_clean_answers'],natural_eos=v['cli_clean_eos'])
a=obs['train'];a['training_budget_ms']=budget
a['observed_original_separate_expert_bytes_per_rank']=split['prefill_expert_bytes_per_rank']+sum(split['decode_expert_bytes_per_rank_per_wave'])
a['expert_footprint_reduction']=1-a['expert_bytes']['union']/a['observed_original_separate_expert_bytes_per_rank']
a['prior_oracle48_ms']=wide
eligible=[k for k in a['bit_exact_reply_variants'] if a['negative_control_pass']]
picked=min(eligible,key=a['target_ms'].__getitem__) if eligible else None
write_json(r/'selection.json',dict(train_only_selection=picked,data=obs,fivefold_proven=False,
    diagnostic_only=True,eligible_for_causal_proposal_study=bool(picked and a['target_ms'][picked]<budget),
    note='Timing covers target input preparation, 40 target layers, every vocabulary prediction, final rank gather and readout, using per-batch maximum rank wall time. The causal proposal is given for free; original HTTP service goodput is not inferred.'))
