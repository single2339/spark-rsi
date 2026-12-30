from pathlib import Path
import json
from spark_rsi.evolve import write_json

r=Path(__file__).parent
def read(p):return json.loads(p.read_text())
def result(folder):
    decision=read(folder/"decision.json")
    if "mean_gain" not in decision: return decision
    groups=[[read(folder/f"{i}-{arm}.json") for i in range(4)] for arm in ("baseline","candidate")]
    goodput=[sum(len(x["rows"]) for x in g)/sum(x["metrics"]["elapsed_s"] for x in g) for g in groups]
    return dict(decision=decision,rps_over_total_time=goodput,total_time_ratio=goodput[1]/goodput[0])
state=read(r/"api/decision.json")
assert state["status"]=="restored"
reports={s:result(r/"api"/s) for s in ("train","validation","test") if s in state and (r/"api"/s/"decision.json").exists()}
recommended="023" if state["recommended"]=="candidate" else "022"
if recommended=="023": reports["deployed"]=result(r/"original-audit")
for out in [r/"api"]+([r/"original-audit"] if recommended=="023" else []):
    h=read(out/"final-health.json")
    assert h["health"]["status"]=="ok" and not h["health"]["warming"] and all(n["lease_released"] and n["running"] for n in h["nodes"].values())
write_json(r/"result.json",dict(recommended=recommended,deployed="original",reports=reports))
print(recommended,{k:round(v["decision"]["mean_gain"]*100,2) if "decision" in v else v for k,v in reports.items()})
