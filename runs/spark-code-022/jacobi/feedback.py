"""Ask the local proposer for a follow-up using only predeclared training results."""
import json
from pathlib import Path
from spark_rsi.bench import http_json, preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

root = Path(__file__).parent
def read(path):
    return json.loads(Path(path).read_text())

cfg = read("domains/spark/engine-config.json")
training = read(root / "train/result.json")
training["total_requests"] = len(training.pop("streams"))
training["exact_complete_requests"] = training.pop("exact")
budget = read(root / "traffic.json")
previous = read("runs/spark-code-011/api/train/decision.json")
evidence = dict(jacobi=training, optimistic_weight_ms=budget["minimum_ms_at_273gb_s"],
                target_ms=budget["fivefold_ms"], incumbent_training_gain=read(root.parent/"result.json")["train"]["mean_gain"],
                widened_verified_draft_training_gain=previous["mean_gain"])
prompt = """You propose TensorFold source experiments for DeepSeek V4.1 Flash TP2, four FIFO clients on two GB10 GPUs. Full exact greedy outputs, natural stops, identical token/cache accounting and quality are mandatory. Training-only results follow. A 24-position constant-seed Jacobi probe rebuilds the prefix and predicts all positions. Its optimistic weight-only model skips wrong rows and grants exact prefix caching and 128 MiB free reuse per sweep. Candidate 022 groups the MoE prefill NCCL calls on 008. An archived independent source change 011 on 008 adaptively widens the existing neural draft horizon to 5/8 and the target expert row path to 20. These changes were not tested together. Decide whether the observed Jacobi schedule warrants funding and propose one next falsifiable patch experiment. There are four requests. The number 24 is the speculative horizon in positions. Evaluate the fixed-seed Jacobi experiment and the proposed neural draft experiment separately: they use different algorithms. Compare the combined candidate against the current promoted version 022. Distinguish incremental gains from evidence for 5x. Return a short JSON object with jacobi_verdict, next_candidate, parent, training_observation, falsification, fivefold_status. No code, no promises, no external data.\n"""
payload = dict(model=cfg["model"], messages=[dict(role="user",content=prompt+json.dumps(evidence))],
               temperature=0, max_tokens=640, chat_template_kwargs={"thinking":False})
write_json(root/"feedback-input.json",payload)
with pair_lock():
    preflight(cfg)
    with http_json(cfg["endpoint"]+"/v1/chat/completions",payload,180) as response:
        raw = json.load(response)
write_json(root/"feedback-response.json",raw)
content = raw["choices"][0]["message"]["content"].strip()
if content.startswith(chr(96)*3):
    content = content.split("\n",1)[1].rsplit(chr(96)*3,1)[0]
decision = json.loads(content)
assert {"jacobi_verdict","next_candidate","parent","training_observation","falsification","fivefold_status"} <= decision.keys()
write_json(root/"feedback.json",decision)
