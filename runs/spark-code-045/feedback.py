"""Return measured training costs to the on-device proposer after timing completes."""
import json
from pathlib import Path

from spark_rsi.bench import http_json, preflight
from spark_rsi.engine_code import pair_lock
from spark_rsi.evolve import write_json

run = Path(__file__).parent
config = json.loads(Path("domains/spark/engine-config.json").read_text())
training = json.loads((run / "native/result.json").read_text())["cases"]["train"]
service = json.loads((run / "development/results.json").read_text())["train"]["035-vs-tiles"]
prompt = f"""You are proposing the next TensorFold source experiment on two GB10s.
Training only. Four concurrent requests must finish with the original token stream.
Relative to build 035 the real exact-grid service had paired mean gain {100*service['mean_gain']:.3f} percent.
The fixed, native four-request generation replay recorded these measurements: {json.dumps(training)}.
Timing arms 0,1,2,3 = padded; synchronization+count, padded; synchronization+count, exact;
and exact with launch sizes supplied from identical input for diagnosis. Arm 3 cannot serve unknown prompts.
Earlier training counters for the 13 decode rounds across 40 layers recorded about 119.5 GB
of physical GPU L2 fills per TP rank for gate/up and down. The physically read bytes track
the routed compressed weight footprint. Prior rounds already tested grouped prefill and head,
gate/up and down kernels, a 4 ms admission window, speculative verification, graph toggles,
L2 windows, and lossless bit-plane coding. Identify which operation a new mechanism would
save; do not assume that fewer launches imply proportionally lower latency.
Decide from these training results how much this optimization could plausibly contribute to a
fivefold HTTP target. Propose one next, falsifiable source experiment. Distinguish timing
variability from a reproducible bottleneck. No test answers, no oracle in serving, no changes
to client count, no truncation. Return JSON with keys decision, evidence, next_experiment,
falsification. Do not invent measurements."""
body = dict(model=config["model"], messages=[dict(role="user", content=prompt)],
            temperature=0, max_tokens=900, chat_template_kwargs={"thinking": False})
write_json(run / "feedback-input.json", body)
with pair_lock():
    preflight(config)
    with http_json(config["endpoint"] + "/v1/chat/completions", body, 150) as stream:
        response = json.load(stream)
write_json(run / "feedback-response.json", response)
content = response["choices"][0]["message"]["content"].strip()
if content.startswith("```"):
    content = content.split("\n", 1)[1].rsplit("```", 1)[0]
write_json(run / "feedback.json", json.loads(content))
