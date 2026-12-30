"""Evidence-gated scheduling-policy evolution. The evaluator stays fixed."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

from rrsi.schedule import edit_budget
from .bench import benchmark, http_json, preflight, validate_policy


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def fingerprint(cfg, tasks):
    files = sorted(Path(__file__).parent.glob("*.py"))
    knowledge = Path(__file__).resolve().parents[1] / "domains/spark/KNOWLEDGE.md"
    payload = json.dumps([cfg, tasks], sort_keys=True).encode() + knowledge.read_bytes()
    return hashlib.sha256(payload + b"".join(p.read_bytes() for p in files)).hexdigest()


def gate(base, candidate, min_gain, *, require_token_sha=False, use_mean_gain=False):
    """Check paired goodput and quality. Always report the small-sample noise estimate."""
    if len(base) != len(candidate) or len(base) < 2:
        return {"accept": False, "reason": "Need at least two paired repeats"}
    for result in base + candidate:
        if result.get("audit_only"):
            return {"accept": False, "reason": "Audit samples are ineligible for promotion"}
        m = result["metrics"]
        if (result["faults"] or m["quality_pass_rate"] != 1 or
                m["slo_pass_rate"] != 1 or m["goodput_rps"] <= 0):
            return {"accept": False, "reason": "Quality, memory or SLO gate failed"}
    gains = []
    for a, b in zip(base, candidate):
        ar = {r["id"]: r for r in a["rows"]}
        br = {r["id"]: r for r in b["rows"]}
        if ar.keys() != br.keys():
            return {"accept": False, "reason": "Task mismatch"}
        for key in ar:
            if require_token_sha:
                token_sha = ar[key].get("engine", {}).get("token_sha")
                if not token_sha or br[key].get("engine", {}).get("token_sha") != token_sha:
                    return {"accept": False, "reason": "Missing or mismatched output token fingerprint"}
            if (ar[key]["text"] != br[key]["text"] or
                    ar[key]["usage"]["completion_tokens"] != br[key]["usage"]["completion_tokens"] or
                    ar[key]["usage"]["prompt_tokens"] != br[key]["usage"]["prompt_tokens"]):
                return {"accept": False, "reason": "Output or token workload changed"}
            ac = ar[key]["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
            bc = br[key]["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
            if ac is None or bc is None or ac != bc:
                return {"accept": False, "reason": "Cache state not comparable"}
        gains.append(b["metrics"]["goodput_rps"] / a["metrics"]["goodput_rps"] - 1)
    mean = statistics.mean(gains)
    margin = 2 * statistics.stdev(gains) / math.sqrt(len(gains))
    threshold_gain = mean if use_mean_gain else mean - margin
    accept = threshold_gain > min_gain
    return {"accept": accept, "reason": "gain clears floor" if accept else "gain does not clear floor",
            "gate_statistic": "paired_mean" if use_mean_gain else "heuristic_lower_gain",
            "relative_gains": gains, "mean_gain": mean, "heuristic_lower_gain": mean - margin,
            "minimum_gain": min_gain}


def compare(cfg, tasks, incumbent, candidate, out, repeats):
    baseline, proposed = [], []
    for rep in range(repeats):
        arms = [("baseline", incumbent), ("candidate", candidate)]
        if rep % 2:
            arms.reverse()
        for label, policy in arms:
            print(f"  {out.name} repeat={rep + 1} {label} {policy}", flush=True)
            result = benchmark(cfg, tasks, policy)
            write_json(out / f"{rep}-{label}.json", result)
            (baseline if label == "baseline" else proposed).append(result)
            if result["faults"]:
                raise RuntimeError(f"Experiment stopped: {result['faults']}")
    result = gate(baseline, proposed, cfg["minimum_gain"])
    write_json(out / "decision.json", result)
    return result


def propose(cfg, incumbent, history, mode):
    options = [{"max_inflight": n, "order": order} for n, order in
               itertools.product((1, 2, 4), ("fifo", "shortest_first"))]
    seen = [incumbent] + [row["proposal"]["policy"] for row in history]
    options = [p for p in options if p not in seen and
               sum(p[k] != incumbent[k] for k in p) <= edit_budget(len(history), 6, 1, 1)]
    if not options:
        return None
    if mode == "grid":
        return {"policy": options[0], "hypothesis": "Enumerate an untested one-field policy edit", "source": "grid"}
    preflight(cfg)
    knowledge = (Path(__file__).resolve().parents[1] / "domains/spark/KNOWLEDGE.md").read_text()
    prompt = ("You propose a bounded TensorFold inference scheduling experiment. "
              "Return only JSON with keys policy and hypothesis. Pick policy exactly from candidates. "
              "Do not modify prompts, model, sampling, output limits, evaluator or SLO. "
              "No commands or code. The fixed workload arrives as one finite batch. "
              "Only proven experiments become the next incumbent.\n" + knowledge +
              "\n" + json.dumps({"incumbent": incumbent, "candidates": options, "history": history}, ensure_ascii=False))
    body = {"model": cfg["model"], "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 400, "temperature": 0, "stream": False,
            "chat_template_kwargs": {"thinking": False}}
    with http_json(cfg["endpoint"] + "/v1/chat/completions", body, cfg["timeout_s"]) as response:
        raw = json.load(response)
    content = raw["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    proposal = json.loads(content)
    if set(proposal) != {"policy", "hypothesis"} or proposal["policy"] not in options:
        raise ValueError("Proposer returned a candidate outside the search space")
    if not isinstance(proposal["hypothesis"], str) or len(proposal["hypothesis"]) > 2000:
        raise ValueError("Invalid hypothesis")
    validate_policy(proposal["policy"])
    return {**proposal, "source": "local_llm", "usage": raw.get("usage"), "raw": content}


def evolve(cfg, tasks, out, rounds, repeats, mode):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = fingerprint(cfg, tasks)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "fingerprint": stamp, "baseline": cfg["baseline_policy"],
        "incumbent": cfg["baseline_policy"], "history": []}
    if state["fingerprint"] != stamp:
        raise ValueError("Code, config or workload changed; start a new run")
    write_json(state_path, state)
    write_json(out / "manifest.json", {"config": cfg, "fingerprint": stamp, "mode": mode, "repeats": repeats})
    for index in range(len(state["history"]), rounds):
        if (out / "STOP").exists():
            break
        proposal = propose(cfg, state["incumbent"], state["history"], mode)
        if proposal is None:
            break
        trial = out / f"round-{index:03d}"
        write_json(trial / "proposal.json", proposal)
        train = compare(cfg, tasks["train"], state["incumbent"], proposal["policy"], trial / "train", repeats)
        validation = {"accept": False, "reason": "train rejected"}
        if train["accept"]:
            validation = compare(cfg, tasks["validation"], state["incumbent"], proposal["policy"], trial / "validation", repeats)
        row = {"round": index, "proposal": proposal, "train": train, "validation": validation,
               "accepted": train["accept"] and validation["accept"]}
        if row["accepted"]:
            state["incumbent"] = proposal["policy"]
        state["history"].append(row)
        write_json(trial / "result.json", row)
        write_json(state_path, state)
        write_json(out / "best_policy.json", state["incumbent"])
        print(json.dumps(row, ensure_ascii=False), flush=True)
    write_json(out / "best_policy.json", state["incumbent"])
    return state
