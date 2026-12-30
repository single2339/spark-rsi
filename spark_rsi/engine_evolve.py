"""Bounded TensorFold engine experiments with a fixed client and evaluator."""
import json
from pathlib import Path

from .bench import benchmark, http_json, validate_policy
from .evolve import fingerprint, gate, write_json
from .engine_remote import SPACE, validate


def validate_profile(profile):
    validate(profile)
    return profile


def engine_proposal(cfg, incumbent, history, mode):
    """The model selects one exact profile; it cannot return executable code."""
    seen = [incumbent] + [r["proposal"]["profile"] for r in history]
    seen.extend(r["parent"] for r in history if "parent" in r)
    candidates = []
    fields = cfg.get("engine_search_fields", ("parallel", "drafts", "graphs", "fix_k"))
    if not fields or any(field not in SPACE for field in fields):
        raise ValueError("Unknown or empty engine search fields")
    for key in fields:
        if key == "fix_k":
            if not incumbent["drafts"]:
                continue
            adaptive = {k: v for k, v in incumbent.items() if k != "fix_k"}
            if adaptive not in seen:
                candidates.append(adaptive)
        for value in SPACE[key]:
            profile = {**incumbent, key: value}
            if profile not in seen:
                candidates.append(profile)
    if not candidates:
        return None
    if mode == "grid":
        return {"profile": candidates[0], "hypothesis": "Test one untried engine parameter", "source": "grid"}
    if mode != "llm":
        raise ValueError("Unknown proposer")
    prompt = ("Propose one TensorFold engine experiment on an existing TP=2 DGX Spark pair. "
              "Return only JSON with keys profile and hypothesis. Pick profile exactly from candidates. "
              "parallel is engine stream capacity; drafts enables speculative decoding; graphs enables CUDA graphs. "
              "fix_k sets the speculative depth used by the scheduler. Omitting it uses model confidence. "
              "Change one field. The client concurrency, task text, sampling, quality checks and SLO are fixed. "
              "Predict the direction of goodput, measured in correct, SLO-compliant requests per second. "
              "Use paired goodput gains and available draft acceptance and round counts to explain the next choice. Give a falsifiable hypothesis. "
              "Failed quality checks or unproven gains must not be treated as improvements.\n" +
              json.dumps({"incumbent": incumbent, "candidates": candidates, "history": history}))
    body = {"model": cfg["model"], "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 400, "temperature": 0, "stream": False,
            "chat_template_kwargs": {"thinking": False}}
    with http_json(cfg["endpoint"] + "/v1/chat/completions", body, cfg["timeout_s"]) as response:
        raw = json.load(response)
    content = raw["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    proposal = json.loads(content)
    if (set(proposal) != {"profile", "hypothesis"} or
            proposal["profile"] not in candidates or
            not isinstance(proposal["hypothesis"], str) or len(proposal["hypothesis"]) > 2000):
        raise ValueError("Invalid engine proposal")
    validate_profile(proposal["profile"])
    return {**proposal, "source": "local_llm", "usage": raw.get("usage")}


class EngineTrialError(RuntimeError):
    def __init__(self, arm, error):
        self.arm = arm
        super().__init__(f"{arm} failed: {error}")


def compare_engines(controller, cfg, tasks, incumbent, candidate, out, repeats, measure=None):
    baseline, proposed = [], []
    policy = validate_policy(cfg.get("engine_client_policy", cfg["baseline_policy"]))
    out = Path(out)
    for repeat in range(repeats):
        arms = [("baseline", incumbent), ("candidate", candidate)]
        if repeat % 2:
            arms.reverse()
        for arm, profile in arms:
            print(f"  engine {out.name} repeat={repeat + 1} {arm} {profile}", flush=True)
            try:
                controller.apply(profile)
                result = (measure or benchmark)(cfg, tasks, policy)
                result["engine_profile"] = dict(profile)
                write_json(out / f"{repeat}-{arm}.json", result)
                if result["faults"]:
                    raise RuntimeError(str(result["faults"]))
            except Exception as exc:
                write_json(out / f"{repeat}-{arm}-failure.json",
                           {"arm": arm, "profile": profile, "error": str(exc)})
                raise EngineTrialError(arm, exc) from exc
            (baseline if arm == "baseline" else proposed).append(result)
    decision = gate(baseline, proposed, cfg["minimum_gain"], require_token_sha=True,
                    use_mean_gain=cfg["minimum_gain"] == 0)
    if out.name == "train":
        for label, runs in (("baseline", baseline), ("candidate", proposed)):
            rows = [row for run in runs for row in run.get("rows", [])]
            fields = ("rounds", "drafted", "accepted")
            if rows and all(all(k in row.get("speculative", {}) for k in fields) for row in rows):
                counts = {k: sum(row["speculative"][k] for row in rows) for k in fields}
                counts["completion_tokens"] = sum(row["usage"]["completion_tokens"] for row in rows)
                decision.setdefault("speculative_totals_by_request", {})[label] = counts
    write_json(out / "decision.json", decision)
    return decision


def starting_profile(cfg, controller, tasks):
    """Carry only a previously audited recommendation onto the same engine."""
    if not cfg.get("engine_seed_run"):
        return dict(controller.baseline), []
    seed = Path(cfg["engine_seed_run"])
    state = json.loads((seed / "engine-state.json").read_text())
    manifest = json.loads((seed / "engine-manifest.json").read_text())
    txn = json.loads((seed / "engine-transaction.json").read_text())
    if (state["status"] != "restored" or txn["phase"] != "restored" or
            not state["audit"]["accept"] or state["recommended"] != state["incumbent"]):
        raise ValueError("Seed requires a completed independent audit")
    for name in ("hosts", "model", "slo", "minimum_gain", "engine_client_policy"):
        if cfg.get(name) != manifest["config"].get(name):
            raise ValueError(f"Seed protocol changed: {name}")
    for role, original in controller.originals.items():
        if original["config_sha256"] != txn["originals"][role]["config_sha256"] or original["image"] != txn["originals"][role]["image"]:
            raise ValueError(f"Seed engine changed: {role}")
    used = {r["id"] for r in json.loads((seed / "engine-audit/0-baseline.json").read_text())["rows"]}
    used.update(state.get("retired_audit_ids", []))
    if any(task["id"] in used for split in tasks.values() for task in split):
        raise ValueError("Retire the seed audit tasks before continuing")
    return dict(validate_profile(state["recommended"])), sorted(used)


def run_engine_evolution(cfg, tasks, out, rounds=1, repeats=2, mode="llm"):
    """Always restore original containers; a recommendation is not deployment."""
    from .engine import EngineController

    if not 1 <= rounds <= 6 or not 2 <= repeats <= 5:
        raise ValueError("rounds must be 1..6; repeats must be 2..5")
    validate_policy(cfg.get("engine_client_policy", cfg["baseline_policy"]))
    if any(not tasks.get(split) for split in ("train", "validation", "test")):
        raise ValueError("Nonempty train, validation and independent test splits required")
    ids = [t["id"] for split in ("train", "validation", "test") for t in tasks[split]]
    if len(ids) != len(set(ids)):
        raise ValueError("Task IDs must be disjoint across all splits")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "engine-state.json"
    if state_path.exists():
        raise ValueError("Engine run already exists; preserve evidence and use a new directory")
    write_json(out / "engine-manifest.json", {
        "fingerprint": fingerprint(cfg, tasks), "config": cfg, "rounds": rounds,
        "repeats": repeats, "proposer": mode, "fixed_client_policy": cfg.get("engine_client_policy", cfg["baseline_policy"]),
    })
    state = {"history": [], "status": "starting", "recommended": None}
    write_json(state_path, state)
    try:
        with EngineController(cfg, out) as controller:
            baseline = dict(validate_profile(controller.baseline))
            start, retired = starting_profile(cfg, controller, tasks)
            state["retired_audit_ids"] = retired
            incumbent = dict(start)
            state.update(baseline=baseline, starting_profile=start, incumbent=incumbent, recommended=start, status="running")
            write_json(out / "recommended-engine-profile.json", start)
            write_json(state_path, state)
            for index in range(rounds):
                if (out / "STOP").exists():
                    state["status"] = "stopped"
                    break
                controller.apply(incumbent)
                proposal = engine_proposal(cfg, incumbent, state["history"], mode)
                if proposal is None:
                    break
                trial = out / f"engine-round-{index:03d}"
                write_json(trial / "proposal.json", proposal)
                train, validation = {"accept": False}, {"accept": False, "reason": "train rejected"}
                try:
                    train = compare_engines(controller, cfg, tasks["train"], incumbent,
                                            proposal["profile"], trial / "train", repeats)
                    if train["accept"]:
                        validation = compare_engines(controller, cfg, tasks["validation"], incumbent,
                                                     proposal["profile"], trial / "validation", repeats)
                except EngineTrialError as exc:
                    if exc.arm == "baseline":
                        raise
                    validation = {"accept": False, "reason": str(exc)}
                accepted = train["accept"] and validation["accept"]
                parent = dict(incumbent)
                if accepted:
                    incumbent = dict(proposal["profile"])
                # Rejection is a real engine rollback before the next round.
                controller.apply(incumbent)
                row = {"round": index, "parent": parent, "proposal": proposal, "train": train,
                       "validation": validation, "accepted": accepted}
                state["history"].append(row)
                state["incumbent"] = incumbent
                write_json(trial / "result.json", row)
                write_json(state_path, state)
            if incumbent != start and state["status"] != "stopped":
                # Test details never enter proposal history; no further rounds after this.
                try:
                    audit_reference = start if incumbent == baseline else baseline
                    state["audit_reference"] = audit_reference
                    audit = compare_engines(controller, cfg, tasks["test"], audit_reference,
                                            incumbent, out / "engine-audit", repeats)
                except EngineTrialError as exc:
                    audit = {"accept": False, "reason": str(exc)}
                    write_json(out / "engine-audit/decision.json", audit)
                state["audit"] = audit
                if audit["accept"]:
                    state["recommended"] = incumbent
            else:
                state["audit"] = {"accept": False, "reason": "No changed accepted candidate or STOP"}
            write_json(state_path, state)
        # __exit__ must complete restoration before a recommendation is published.
        state["status"] = "restored"
        write_json(out / "recommended-engine-profile.json", state["recommended"])
        write_json(state_path, state)
        return state
    except BaseException as exc:
        state["status"] = "failed"
        state["error"] = str(exc)
        state["recommended"] = state.get("starting_profile", state.get("baseline"))
        write_json(state_path, state)
        if state["recommended"]:
            write_json(out / "recommended-engine-profile.json", state["recommended"])
        raise
