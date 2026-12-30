"""Profile and compare reviewed TensorFold binaries on the transactional Spark pair."""
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
from pathlib import Path
import subprocess

from .bench import http_json
from .engine import EngineController
from .evolve import write_json


class CodeController(EngineController):
    variant = "original"

    def remote(self, host, role, action, **extra):
        if action == "prepare":
            if isinstance(self.variant, dict):
                extra["binary"] = self.variant[role]
        return super().remote(host, role, action, **extra)

    def switch(self, profile, variant):
        if variant != self.variant:
            self.current = None
        self.variant = variant
        return self.apply(profile)


def ssh(host, command, timeout=120):
    return subprocess.run(["/usr/bin/ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                           "-o", "ConnectTimeout=5", host, command], text=True, capture_output=True,
                          check=True, timeout=timeout).stdout


def valid_fill_counters(log):
    # NCU raw CSV has a units row before the per-kernel records.
    records = csv.DictReader(line for line in log.splitlines() if line.startswith('"'))
    next(records, None)
    metric = "lts__d_sectors_fill_sysmem.sum"
    rows = list(records)
    return bool(rows) and all(
        r.get("profiler__replayer_passes") == "1" and (r.get(metric) or "").isdigit()
        for r in rows
    ) and any(int(r[metric]) > 0 for r in rows)


def grouped_prefill_summary(ranks):
    """Summarize exclusive CUDA stream intervals from the instrumented grouped prefill."""
    import math

    stages = ("setup", "replay_and_engram", "draft_tap", "attention_mix", "attention",
              "attention_gather", "ffn_mix", "expert_route", "experts", "expert_gather",
              "head_and_drafter_absorb")
    bursts = {role: [row for row in ranks[role] if "prefill_clock_rows" in row and row.get("warm_rep", 1) > 0]
              for role in ("head", "worker")}
    if not any(bursts.values()):
        return {}
    shapes = [[(r.get("warm_rep"), r["inputs"], r["prefill_clock_rows"], r["events"]) for r in rows] for rows in bursts.values()]
    if not shapes[0] or shapes[0] != shapes[1]:
        raise ValueError("Both ranks must time the same grouped prefill")
    result = {}
    for role, rows in bursts.items():
        sums = dict.fromkeys(stages, 0.0)
        for row in rows:
            intervals = dict(zip(stages, row["exclusive_ms"], strict=True))
            total = row["total_ms"]
            if (not math.isfinite(total) or total <= 0
                    or not all(math.isfinite(v) and v >= 0 for v in intervals.values())
                    or abs(sum(intervals.values()) - total) > max(0.25, total * 0.001)):
                raise ValueError(f"{role} exclusive prefill intervals do not reconcile")
            for stage, ms in intervals.items():
                sums[stage] += ms
        result[role] = {"shapes": shapes[0], "prefill_ms": sum(r["total_ms"] for r in rows),
                        "exclusive_ms": sums}
    return result


def phase_profile(cfg, tasks, profile, out, lane_binary=None, *, expert_markers=True, nsight_compute=False, round_wall_only=False):
    from .bench import preflight
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    requests = []
    for task in tasks:
        body = {"model": cfg["model"], "messages": [{"role": "user", "content": task["prompt"]}],
                "chat_template_kwargs": {"thinking": False}, "add_generation_prompt": True}
        with http_json(cfg["endpoint"] + "/tokenize", body) as response:
            ids = json.load(response)["tokens"]
        requests.append({"name": task["id"], "prompt": ids, "max_tokens": task["max_tokens"]})
    write_json(out / "protocol.json", {"model": cfg["model"], "profile": profile, "lane_binary": lane_binary,
               "inflight": cfg["engine_client_policy"]["max_inflight"], "round_wall_only": round_wall_only, "requests": requests})
    with CodeController(cfg, out) as controller:
        preflight(cfg)
        controller.phase, controller.current = "changing", None
        controller.journal()
        for host, role in controller.nodes:
            controller.remote(host, role, "stop")
        for host, role in controller.nodes:
            controller.remote(host, role, "prepare", phase_profile=True, requests=requests, profile=profile,
                              inflight=cfg["engine_client_policy"]["max_inflight"], binary=lane_binary, nsight_compute=nsight_compute, round_wall_only=round_wall_only)
        for host, role in reversed(controller.nodes):
            controller.remote(host, role, "start")
        def collect(node):
            host, role = node
            code = ssh(host, "docker wait dsv41-1017-exl3-tf", timeout=200).strip()
            log = ssh(host, "docker logs dsv41-1017-exl3-tf 2>&1")
            (out / f"{role}.log").write_text(log)
            rows = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
            if nsight_compute and not valid_fill_counters(log):
                raise RuntimeError(f"{role} did not report single-pass L2 system-memory fills")
            if code != "0" or not rows:
                raise RuntimeError(f"{role} phase profile failed, see {role}.log")
            return role, rows
        with ThreadPoolExecutor(2) as pool:
            ranks = dict(pool.map(collect, controller.nodes))
        grouped = grouped_prefill_summary(ranks)
        for role, rows in ranks.items():
            clocks = next((row["round_clock_us"] for row in rows if "round_clock_us" in row), {})
            if clocks.get("rounds", 0) <= 0:
                raise RuntimeError(f"{role} did not report decode clocks")
            if not round_wall_only and lane_binary and expert_markers and not grouped and not all(clocks.get(phase, [0])[0] > 0 for phase in
                                       ("expert_prep", "expert_gate_up", "expert_down")):
                raise RuntimeError(f"{role} did not report all three expert phases")
        if round_wall_only and not any(row.get("profile", {}).get("forward_ms", 0) > 0 for row in ranks["head"]):
            raise RuntimeError("Head did not report synchronized forward timing")
        if not round_wall_only and not any("phases_ms" in row for row in ranks["head"]):
            raise RuntimeError("Head did not report decode phase timings")
        write_json(out / "profile.json", ranks)
        if grouped:
            write_json(out / "prefill-clock.json", grouped)


def pair_lock():
    lock = (Path(__file__).resolve().parents[1] / "runs/spark-pair.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        lock.close()
        raise
    return lock


def training_burst_times(run):
    """Return paired service timings for the proposer, using training samples only."""
    import math

    samples = []
    train = Path(run) / "train"
    for base in sorted(train.glob("*-baseline.json")):
        repeat = base.name.removesuffix("-baseline.json")
        candidate = train / f"{repeat}-candidate.json"
        if not repeat.isdecimal() or not candidate.is_file():
            continue
        pair = {}
        for label, path in (("baseline", base), ("candidate", candidate)):
            record = json.loads(path.read_text())
            rows = record.get("rows", [])
            burst = record.get("metrics", {}).get("elapsed_s")
            fills = [row.get("engine", {}).get("prefill_seconds") for row in rows]
            if (not fills or record.get("faults") or not all(row.get("ok") for row in rows)
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in [burst, *fills])):
                break
            pair[label] = {"burst_s": burst, "longest_request_prefill_s": max(fills)}
            if "prefill_groups" in record:
                pair[label]["prefill_groups"] = record["prefill_groups"]
            windows = [(r.get("ttft_s"), r.get("e2e_s")) for r in rows]
            if all(isinstance(t, (float, int)) and math.isfinite(t) for w in windows for t in w):
                if all(0 <= first <= end for first, end in windows):
                    pair[label]["longest_after_first_content_s"] = max(end - first for first, end in windows)
        if len(pair) == 2:
            samples.append({"repeat": int(repeat), **pair})
    return samples


def propose_patch(cfg, profile_file, source_dir, out, feedback="", previous=None, target="decode"):
    """Request a localized source edit. Save it for review without executing model output."""
    import difflib
    import hashlib
    source_dir, out = Path(source_dir), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ranks = json.loads(Path(profile_file).read_text())
    if target == "grouped-prefill-hotspot":
        for role in ("head", "worker"):
            warmed = [row["warm_rep"] for row in ranks[role] if row.get("warm_rep", 0) > 0]
            if len(set(warmed)) < 2:
                raise ValueError(f"{role} requires repeated warm grouped prefill measurements")
        if not any(row.get("warm_logits_words", 0) > 0 for row in ranks["head"]):
            raise ValueError("Expected identical prompt logits across warm repetitions")
        ranks = grouped_prefill_summary(ranks)
        if not ranks:
            raise ValueError("Expected grouped prefill clocks from both ranks")
        leaders = [max(r["exclusive_ms"], key=r["exclusive_ms"].get) for r in ranks.values()]
        if leaders[0] != leaders[1]:
            raise ValueError("The ranks disagree on the largest grouped prefill interval")
        hottest = leaders[0]
    elif target == "draft-span":
        records = ranks["summary"].values()
        if not any(x["starts"] > 0 and x["changed"] > 0 and x["span"] > x["native"] for x in records):
            raise ValueError("No measured gain from matching draft prefixes against history")
        ranks = {k: sum(x[k] for x in records) for k in ("starts", "changed", "span", "native")}
        hottest = "draft_span"
    elif target == "prefill-output-projection":
        import math
        replays = ranks["replays"]
        if len(replays) < 2:
            raise ValueError("Expected two warmed prefill replays")
        evidence = []
        for replay in replays:
            trial = {}
            for role in ("head", "worker"):
                sample = replay[role]
                phases = {k: v for k, v in sample["ms"].items() if k != "small_expert"}
                predictions = sample["predictions"]
                if not predictions or any(p["different"] or p["positions"] <= 0 for p in predictions):
                    raise ValueError(f"{role} prefill replay changed target tokens")
                if not phases or not all(math.isfinite(v) and v >= 0 for v in phases.values()):
                    raise ValueError(f"{role} has invalid prefill timings")
                if phases.get("output", 0) <= 0 or max(phases, key=phases.get) != "output":
                    raise ValueError(f"{role} did not identify an output-projection hotspot")
                trial[role] = phases
            evidence.append(trial)
        ranks = evidence
        hottest = "prefill_output_projection"
    elif target == "draft-width-by-demand":
        trace = ranks["native_trace"]
        if (trace["head"] != trace["worker"] or ranks["wide_prefix"] <= 0
                or not any(0 < row["native_requested"] <= 5 and 1 <= row["streams"] <= 4
                           and row["passes"] > 0 for row in trace["head"])):
            raise ValueError("Expected matching native short passes and successful wide prefixes")
        hottest = "draft_block_work"
    elif target == "draft-horizon":
        eligible = [width for width in ("6", "8") if ranks[width]["count"] > 0
                    and ranks[width]["calls_over_five"] > 0 and ranks[width]["draft_ms"] > 0
                    and ranks[width]["wide_matches"] > ranks[width]["actual_width_native_matches"]]
        if not eligible:
            raise ValueError("No observed improvement in the wider draft prefixes")
        width = max(eligible, key=lambda w: ranks[w]["wide_matches"])
        hottest = "draft_prefix"
    elif target == "prefill-sparse-gate":
        bins = ranks["routed_row_histogram"]
        if len(bins) != 5 or not sum(bins) or 2 * sum(bins[:2]) <= sum(bins):
            raise ValueError("Expected most active experts to receive at most eight rows")
        for role in ("head", "worker"):
            replay = ranks["ranks"][role]
            if any(replay[k]["nonfinite"] or replay[k]["different"] or replay[k]["words"] <= 0
                   for k in ("0", "2", "6")) or not 0 < replay["0"]["ms"] < min(replay[k]["ms"] for k in ("2", "6")):
                raise ValueError(f"{role} did not confirm the sparse down projection evidence")
        hottest = "prefill_gate_up"
    elif target == "prefill-admission":
        groups = []
        for burst in ranks:
            shapes = [[(g["requests"], g["rows"]) for g in burst[role]] for role in ("head", "worker")]
            if not shapes[0] or shapes[0] != shapes[1]:
                raise ValueError("Expected matching grouped admission traces on both ranks")
            groups.append(shapes[0])
        if not any(len(burst) > 1 for burst in groups):
            raise ValueError("Expected a burst split into multiple prefill groups")
        ranks = {"same_burst_groups": groups}
        hottest = "split_grouped_prefill"
    elif target == "prefill-gate-up":
        totals = {}
        for role in ("head", "worker"):
            groups = [g for burst in ranks for g in burst[role]]
            if not groups:
                raise ValueError(f"{role} has no grouped prefill measurements")
            phases = {phase: sum(g["ms"][phase] for g in groups) for phase in groups[0]["ms"]}
            if phases["gate_up"] <= 0 or max(phases, key=phases.get) != "gate_up":
                raise ValueError(f"{role} did not identify gate/up as the grouped prefill bottleneck")
            totals[role] = {"groups": len(groups), "input_rows": sum(g["rows"] for g in groups), "ms": phases}
        ranks = totals
        hottest = "gate_up"
    elif target == "wide-verify":
        if not all(ranks[role].get("kernel") == "_rowmm_parts" and
                   ranks[role].get("error") == "MissingTritonVariant" and
                   16 < ranks[role].get("rows", 0) <= 24 for role in ("head", "worker")):
            raise ValueError("Expected a missing wide routing kernel on both ranks")
        hottest = "_rowmm_parts"
    elif target == "prefill-batch":
        from statistics import median
        evidence = {}
        for role in ("head", "worker"):
            arms = ranks[role]
            for arm in ("separate", "joined"):
                if arms[arm]["nonfinite"] or arms[arm]["different_words"] or not arms[arm]["compared_words"]:
                    raise ValueError(f"{role} batch replay did not reproduce native outputs")
            if len(arms["paired_speedups"]) < 2 or median(arms["paired_speedups"]) <= 1:
                raise ValueError(f"{role} did not benefit from batching")
            evidence[role] = {arm: arms[arm]["median_ms"] for arm in ("separate", "joined")}
        ranks = evidence
        hottest = "prefill_moe"
    else:
        ranks = {role: [row for row in rows if any(key in row for key in
                        ("profile", "follow_profile", "round_clock_us", "phases_ms", "prefill_phases_ms"))]
                 for role, rows in ranks.items()}
        key = "prefill_phases_ms" if target == "prefill-gather" else "phases_ms"
        phases = next(row[key] for row in ranks["head"] if key in row)
        hottest = max(phases, key=phases.get)
    if target == "grouped-prefill-hotspot":
        if hottest == "experts":
            name = "zig/src/families/dsv41/exl3_experts.zig"
            start, stop = "pub fn promptBatch(", "pub fn decode("
        elif hottest == "attention":
            name = "zig/src/families/dsv41/prompt.zig"
            start, stop = "pub fn attention(", "pub fn torchTopk("
        else:
            name = "zig/src/families/dsv41/model.zig"
            start, stop = "    pub fn fillGroup(", "    /// The prompt"
        guidance = (f"Target the measured {hottest} interval of grouped prefill. Keep the "
                    "FP32 reduction order and individual KV states. Check bytes, dependencies "
                    "and buffer lifetimes against the supplied source before changing a launch.")
    elif target == "draft-span":
        name = "zig/src/families/dsv41/lanes.zig"
        start, stop = "    fn extendSpan(", "    fn probabilitiesFn("
        guidance = ("Implement the measured prefix handoff in extendSpan. Return zero if no extension. "
                    "For each j from 1 through draft_ids.len and each end from 3 up to history.len EXCLUSIVE, "
                    "compare up to 32 tokens backward between history[:end] and the virtual history+draft_ids[:j]. "
                    "Require at least 3 matched tokens. Choose the lexicographically greatest triple "
                    "(match length, j, end) among all matches, then copy draft_ids[:j] followed by "
                    "history[end:] truncated to out.len. Only emit if longer than draft_ids. No allocation, "
                    "no mutation of history or model state. Treat empty inputs and short buffers safely. Zig 0.16.")
    elif target == "prefill-output-projection":
        name = "zig/src/families/dsv41/prompt.zig"
        start, stop = "    // wo_a:", "/// kv_source_update"
        guidance = ("Optimize only the measured TP2 output projection in attention. Inspect wo_a and wo_b, "
                    "preserve input and output strides, output dtypes and the two-dimensional TP fallback. "
                    "The existing grouped compressed linear supports 1..128 rows. A longer chunk uses full "
                    "weight unpack and prompt GEMM. Use prior measured projection timings or review feedback "
                    "when choosing which kernel to use. Preserve other shapes and all sampling behavior.")
    elif target == "draft-width-by-demand":
        name = "zig/src/families/dsv41/model.zig"
        start, stop = "    pub fn pass(m: *Model", "        var all_drafts:"
        guidance = ("Inside Model.pass, immediately before the current early return, add a short-pass branch "
                    "only when dr.n == 8, steps <= 5, and tokens.len <= 4. Temporarily set dr.n to 5, defer "
                    "restoring the original width, and return dr.pass with all existing arguments. The two ranks "
                    "receive the same steps. Preserve every other path. Use no request IDs or expected outputs.")
    elif target == "draft-horizon":
        name = "zig/src/families/dsv41/model.zig"
        start, stop = "        m.rd = try round.Round.init", "        try m.stream.synchronize();"
        guidance = (f"The {width}-position draft block matched the most real target tokens on training inputs. "
                    f"Set m.dr.?.n to {width} after initializing the drafter, only for the measured TP2 model "
                    "with m.world == 2, m.eng.c.hidden == 5120, configured native draft width 5, "
                    "m.streams <= 8 and o.graphs disabled. Use the actual model fields in the feedback. "
                    "Leave the target, pool and existing graphs alone. The adapter preserves batched and fallback shapes.")
    elif target == "prefill-sparse-gate":
        name = "zig/src/families/dsv41/exl3_experts.zig"
        start, stop = "pub const Kernels = struct", "    a.add(limit);"
        guidance = ("Down replay on identical activations favored the 32-row grouped_rows kernel over 64-row MMA. "
                    "Test this hypothesis on gate/up. The kit also contains the folded grouped_rows variant "
                    "<CB,8,4,1,LO,HI,2,true>. Add an optional three-slot registry for it alongside k.rows, "
                    "and populate it in the grouped_rows branch without losing existing down registration. "
                    "Only for d=5120, i=1152, cgu[2]=4, and an available folded kernel, use "
                    "the ten existing gate/up pointer arguments, then ints d,i,p,cgu[2],maxm,slots,n_d "
                    "(no warps argument), sc.work_d (32-row worklist), grid (1,i/128,2*n_d), 128 threads. "
                    "Otherwise retain the existing MMA launch ABI verbatim. Folded kernel produces both matrices' "
                    "reduced FP32 output, so keep downstream epilogue, routing and allocation unchanged.")
    elif target == "prefill-admission":
        name = "zig/src/core/lane_host.zig"
        start, stop = "    fn admitOne(", "        var jobs: [4]*Job"
        guidance = ("Four concurrent requests arrive in a burst and together fit the existing 512-row limit. "
                    "Try one 4ms coalescing delay only when the engine has no admitted jobs, 1-3 queued jobs, "
                    "multiple available lanes and an eligible short text job at the head. Never hold the mutex "
                    "during sleep. Use std.Io.sleep(h.io, .fromMilliseconds(4), .awake) catch {}; "
                    "check queue state under the mutex before and after sleeping. Reuse the original count loop, "
                    "FIFO order and fallback, and skip the wait for an empty queue, shutdown or pending cancellations.")
    elif target == "prefill-gate-up":
        name = "zig/src/families/dsv41/exl3_experts.zig"
        start, stop = "        names = elf.Symbols.init(cb_cubin)", "    pub fn unload("
        guidance = ("Optimize grouped gate/up kernel selection. The installed experts cubin contains folded "
                    "grouped_mma_kernel variants with KB=2 and KB=4 and an identical launch ABI. "
                    "Try KB=2 with its smaller static shared-memory footprint to increase resident blocks. "
                    "All shapes reaching this dispatch already require a K chain divisible by four. "
                    "Keep KB=4 as fallback per range, independent of ELF symbol order, and leave other kernels untouched.")
    elif target == "wide-verify":
        name = "zig/src/families/dsv41/tri_norm.zig"
        start, stop = "pub fn rowmmGate(", "\n/// route: picks"
        guidance = ("Preserve the existing native launches for supported shapes. For 17-24 verification rows "
                    "at K=5120, split only the gate projection along independent rows into blocks of up to "
                    "16 using rowmmGate itself; preserve per-row chunk sums, BF16 input and FP32 output byte strides, "
                    "and return the original nonzero kc. Do not subdivide target-model verification or the MoE experts.")
    elif target == "prefill-batch":
        name = "zig/src/families/dsv41/exl3_experts.zig"
        start, stop = "/// routed(x,", "/// experts_grouped.cuh's DecodeEpi"
        guidance = ("Add a Zig primitive to pack independent routed row groups, call prompt once and scatter "
                    "the partial outputs. Each input already has its own routing. Preserve the existing scalar path. "
                    "Use the caller's preallocated device buffers. Use review feedback for the caller contract.")
    elif target == "prefill-gather" and hottest in ("gather_a", "gather_m"):
        name = "zig/src/families/dsv41/prompt.zig"
        start, stop = "pub fn gather(e:", "\n/// Layer `li`'s FFN mixes"
        guidance = "Optimize the prefill attention and FFN gathers. Preserve the 2D path and the rank-major fp32 bytes."
    elif target == "decode" and hottest in ("moe", "expert_prep", "expert_gate_up", "expert_down"):
        name = "zig/src/families/dsv41/exl3_experts.zig"
        start, stop = "pub fn decodeLaunches(", "\ntest "
        guidance = "Optimize MoE decode for D=5120 and I=1152. Scratch is sized for the original maximum."
    else:
        raise ValueError(f"Review source mapping for measured phase {hottest}")
    source = (source_dir / name).read_text()
    begin = source.index(start)
    end = source.index(stop, begin)
    context = source[begin:end]
    history = {}
    if previous:
        previous = Path(previous)
        outcome = json.loads((previous / "decision.json").read_text())
        builds = json.loads((previous / "build-manifest.json").read_text())
        history = {"patch_sha256": builds["patch_sha256"], "source_diff": builds.get("source_diff"),
                   "train": outcome.get("train"), "validation": outcome.get("validation")}
        timings = training_burst_times(previous)
        if timings:
            history["paired_training_seconds"] = timings
    schema = ("Return hypothesis and an edits array of 1-4 objects each with literal old and new strings. "
              if target == "prefill-sparse-gate" else "Output JSON only with keys hypothesis, old, new. ")
    prompt = ("Act as the TensorFold engine source optimizer. " + schema +
              "Propose one small compilable Zig source patch for TP2 inference. old must match exactly once "
              "in the supplied function; new replaces old. Optimize GPU work under the observed multi-row workload. "
              "Use the measured phase and previous trial to pick an optimization. "
              "Honor the review feedback. Return a complete edit that changes executed work. "
              "Preserve unsupported shapes, weights, routing, input and output work, sampling, and evaluator. "
              "No shell commands. " + guidance + "\n"
              + json.dumps({"timings": ranks, "function": context, "review_of_previous_proposal": feedback, "previous_trial": history}))
    payload = {"model": cfg["model"], "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": 1400, "chat_template_kwargs": {"thinking": False}}
    with http_json(cfg["endpoint"] + "/v1/chat/completions", payload, 180) as response:
        raw = json.load(response)
    write_json(out / "response.json", raw)
    content = raw["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    proposal = json.loads(content)
    edits = proposal["edits"] if target == "prefill-sparse-gate" else [proposal]
    if not 1 <= len(edits) <= 4:
        raise ValueError("Unusable number of source replacements")
    for edit in edits:
        old, new = edit["old"], edit["new"]
        if not old or old == new or context.count(old) != 1 or len(new) > 5000:
            raise ValueError("Unusable source replacement")
        context = context.replace(old, new)
    changed = source[:begin] + context + source[end:]
    if changed == source:
        raise ValueError("Source replacements produced no change")
    patch = "".join(difflib.unified_diff(source.splitlines(True), changed.splitlines(True),
                                         fromfile="a/" + name, tofile="b/" + name))
    (out / "candidate.patch").write_text(patch)
    write_json(out / "proposal.json", {"model": cfg["model"], "phase": hottest, "file": name,
               "source_sha256": hashlib.sha256(source.encode()).hexdigest(), "hypothesis": proposal["hypothesis"]})


def grouped_dispatch(nodes):
    records = {}
    for host, role in nodes:
        lines = ssh(host, "docker logs dsv41-1017-exl3-tf 2>&1")
        marker = '{"group_prefill":'
        records[role] = [json.loads(line[line.index(marker):]) for line in lines.splitlines() if marker in line]
    return records


def measure_grouped(cfg, tasks, policy, controller, out, *, audit_only=False):
    from .bench import benchmark
    options = {"audit_only": True} if audit_only else {}
    if controller.variant == "original":
        return benchmark(cfg, tasks, policy, **options)
    before = grouped_dispatch(controller.nodes)
    sample = benchmark(cfg, tasks, policy, **options)
    after = grouped_dispatch(controller.nodes)
    groups = {role: rows[len(before[role]):] for role, rows in after.items()}
    with (out / "dispatch.jsonl").open("a") as log:
        log.write(json.dumps({"ids": [t["id"] for t in tasks], "groups": groups}) + "\n")
    if not groups["head"] or groups["head"] != groups["worker"]:
        raise RuntimeError("API batch did not exercise grouped prefill on both ranks")
    sample["prefill_groups"] = [{"requests": g["group_prefill"], "input_rows": g["input_rows"]}
                                for g in groups["head"]]
    return sample


def compare_builds(cfg, tasks, profile, manifest, out, repeats=2, *, candidate_profile=None):
    from .engine_evolve import EngineTrialError, compare_engines
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    splits = ("regression", "train", "validation", "test")
    ids = [row["id"] for split in splits for row in tasks[split]]
    prompts = [row["prompt"] for split in splits for row in tasks[split]]
    if (len(ids) != len(set(ids)) or len(prompts) != len(set(prompts))
            or not all(tasks[s] for s in splits) or not 2 <= repeats <= 5):
        raise ValueError("Disjoint non-empty splits and paired repeats required")
    write_json(out / "build-manifest.json", manifest)
    write_json(out / "protocol.json", {"config": cfg, "profile": profile, "candidate_profile": candidate_profile or profile, "tasks": tasks, "repeats": repeats})
    reference = "parent" if "parent" in manifest else "original"
    result = {"status": "running", "recommended": reference}
    write_json(out / "decision.json", result)
    try:
        with CodeController(cfg, out) as controller:
            from .bench import benchmark
            grouped = {"candidate": manifest.get("verify_grouped_prefill", False),
                       "parent": manifest.get("parent_verify_grouped_prefill", False)}
            active_label = None
            def measure(cfg, tasks, policy):
                if grouped.get(active_label):
                    return measure_grouped(cfg, tasks, policy, controller, out)
                return benchmark(cfg, tasks, policy)
            quality = {}
            class Arm:
                def apply(self, arm):
                    nonlocal active_label
                    label = arm["build"]
                    hashes = manifest[label]
                    controller.switch({k: v for k, v in arm.items() if k != "build"}, "original" if label == "original" else hashes)
                    active_label = label
                    for host, role in controller.nodes:
                        path = ("/opt/tensorfold/native/bin/tensorfold-native" if role == "head"
                                else "/opt/tensorfold/bin/tf-dsv41-lanes")
                        checks = ssh(host, "docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe " + path)
                        if [line.split()[0] for line in checks.splitlines()] != [hashes[role]] * 2:
                            raise RuntimeError(f"{role} is not running the declared {label} binary")
                    if label not in quality:
                        sample = measure(cfg, tasks["regression"], cfg["engine_client_policy"])
                        write_json(out / f"regression-{label}.json", sample)
                        if sample["faults"] or sample["metrics"]["quality_pass_rate"] != 1:
                            raise RuntimeError(f"{label} failed independent functional regression")
                        if any(not r.get("engine", {}).get("token_sha") for r in sample["rows"]):
                            raise RuntimeError(f"{label} did not report independent regression token fingerprints")
                        quality[label] = {r["id"]: (r["text"], r["usage"]["completion_tokens"],
                                                   r["engine"].get("token_sha")) for r in sample["rows"]}
                        if label == "candidate" and quality[label] != quality[reference]:
                            raise RuntimeError(f"Independent regression outputs differ from {reference}")
            for split in ("train", "validation", "test"):
                try:
                    decision = compare_engines(Arm(), cfg, tasks[split], {**profile, "build": reference},
                                               {**(candidate_profile or profile), "build": "candidate"}, out / split, repeats,
                                               **({"measure": measure} if any(grouped.values()) else {}))
                except EngineTrialError as exc:
                    if exc.arm == "baseline":
                        raise
                    decision = {"accept": False, "reason": str(exc)}
                result[split] = decision
                if not decision["accept"]:
                    break
        result["status"] = "restored"
        if result.get("test", {}).get("accept"):
            result["recommended"] = "candidate"
    except BaseException as exc:
        result.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(out / "decision.json", result)
    return result


def stage_build(cfg, work, patch, out, *, verify_grouped_prefill=False):
    """Transfer content-addressed binaries. Verify both ends before the first restart."""
    import hashlib
    import re
    import tempfile

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", work):
        raise ValueError("Invalid build directory")
    builder = cfg["hosts"][1]
    out = Path(out)
    patch_bytes = Path(patch).read_bytes()
    manifest = {"original": {}, "candidate": {}, "patch_sha256": hashlib.sha256(patch_bytes).hexdigest(),
                "source_diff": patch_bytes.decode()}
    if verify_grouped_prefill:
        manifest["verify_grouped_prefill"] = True
    for host, role, relative in zip(cfg["hosts"], ("head", "worker"), ("native/bin/tensorfold-native", "bin/tf-dsv41-lanes")):
        name = Path(relative).name
        manifest["original"][role] = ssh(host, "docker exec dsv41-1017-exl3-tf sha256sum /opt/tensorfold/" + relative).split()[0]
        with tempfile.TemporaryFile() as binary:
            src = f".local/state/spark-rsi/{work}/candidate-out/{relative}"
            subprocess.run(["/usr/bin/ssh", "-o", "BatchMode=yes", builder, f"cat {src}"], stdout=binary, check=True, timeout=120)
            binary.seek(0)
            digest = hashlib.sha256(binary.read()).hexdigest()
            binary.seek(0)
            dest = f".local/state/spark-rsi/builds/{digest}"
            command = (f"set -eu; umask 077; mkdir -p {dest}; tmp=$(mktemp {dest}/.install.XXXXXXXX); "
                       f"trap 'rm -f \"$tmp\"' EXIT; cat > \"$tmp\"; "
                       f"test $(sha256sum < \"$tmp\" | cut -d' ' -f1) = {digest}; chmod 0555 \"$tmp\"; mv \"$tmp\" {dest}/{name}")
            subprocess.run(["/usr/bin/ssh", "-o", "BatchMode=yes", host, command], stdin=binary, check=True, timeout=120)
        manifest["candidate"][role] = digest
    write_json(out, manifest)
    return manifest


def compose_patch(parent, proposal, source, out):
    """Compose a reviewed child edit against the deployed sources and keep both digests."""
    import difflib
    import hashlib
    import tempfile

    base = json.loads((parent / "proposal.json").read_text())
    edit = json.loads((proposal / "proposal.json").read_text())
    first = (parent / "candidate.patch").read_bytes()
    second = (proposal / "candidate.patch").read_bytes()
    def digest(data):
        return hashlib.sha256(data).hexdigest()
    if digest(first) != base["patch_sha256"]:
        raise ValueError("Parent patch digest differs")
    name = edit["file"]
    paths = sorted(set(base["source_files"]) | {name})
    if any(Path(p).is_absolute() or ".." in Path(p).parts for p in paths):
        raise ValueError("Expected relative source paths")
    original = {}
    parts = []
    with tempfile.TemporaryDirectory() as directory:
        tree = Path(directory)
        for p in paths:
            original[p] = (source / p).read_bytes()
            if p in base["source_files"] and digest(original[p]) != base["source_files"][p]:
                raise ValueError(f"Parent source differs for {p}")
            (tree / p).parent.mkdir(parents=True, exist_ok=True)
            (tree / p).write_bytes(original[p])
        for index, (patch, expected) in enumerate(((first, set(base["source_files"])), (second, {name}))):
            stat = subprocess.run(["/usr/bin/git", "apply", "--numstat", "-"], cwd=tree, input=patch,
                                  capture_output=True, check=True).stdout.decode().splitlines()
            if {line.split("\t")[-1] for line in stat} != expected:
                raise ValueError("Patch touches undeclared source paths")
            if index == 1 and digest((tree / name).read_bytes()) != edit["source_sha256"]:
                raise ValueError("Child source differs from its parent")
            subprocess.run(["/usr/bin/git", "apply", "-"], cwd=tree, input=patch, check=True)
        touched = {}
        for p in paths:
            changed = (tree / p).read_bytes()
            if changed != original[p]:
                touched[p] = digest(original[p])
                parts.extend(difflib.diff_bytes(difflib.unified_diff, original[p].splitlines(True),
                             changed.splitlines(True), ("a/" + p).encode(), ("b/" + p).encode()))
    combined = b"".join(parts)
    if not combined:
        raise ValueError("Composed patch is empty")
    out.mkdir(parents=True, exist_ok=False)
    (out / "candidate.patch").write_bytes(combined)
    write_json(out / "proposal.json", {**base, "target": edit["phase"], "hypothesis": edit["hypothesis"],
               "source_files": touched, "patch_sha256": digest(combined), "parent_sha256": digest(first),
               "child_sha256": digest(second)})


def compile_patch(cfg, proposal, out):
    """Replay the known Spark build recipe against an isolated copy of the deployed source."""
    import hashlib
    import uuid

    proposal, out = Path(proposal), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((proposal / "proposal.json").read_text())
    patch = (proposal / "candidate.patch").read_bytes()
    stats = subprocess.run(["/usr/bin/git", "apply", "--numstat", "-"], input=patch,
                           capture_output=True, check=True).stdout.decode().splitlines()
    family = "zig/src/families/dsv41/"
    if "source_files" in meta:
        sources = meta["source_files"]
        allowed = {family + f for f in ("exl3_experts.zig", "prompt.zig", "model.zig", "lanes.zig", "lanes_main.zig",
                                         "tri_norm.zig", "tri_basic.zig", "tri_hc.zig", "draft.zig", "weights.zig", "round.zig")}
        allowed.add("zig/kernels/cuda/experts_prefill.cu")
        allowed.update(("zig/src/core/lane_host.zig", "zig/src/core/lanes/backend.zig", "zig/src/core/lanes/config.zig", "zig/src/core/lanes/engine.zig", "zig/src/core/lanes/windows.zig", "zig/src/native/cuda.zig"))
        if hashlib.sha256(patch).hexdigest() != meta["patch_sha256"]:
            raise ValueError("Reviewed patch digest differs")
    else:
        sources = {meta["file"]: meta["source_sha256"]}
        allowed = {family + "exl3_experts.zig", family + "prompt.zig", family + "tri_norm.zig"}
    touched = [line.split("\t")[-1] for line in stats]
    if not sources or sorted(sources) != sorted(touched) or not set(sources) <= allowed:
        raise ValueError("Patch paths differ from the reviewed TensorFold source files")
    builder = cfg["hosts"][1]
    work = "code-" + uuid.uuid4().hex
    root = f".local/state/spark-rsi/{work}"
    source = "deepseek-1017-data/root-cause/src"
    for file, digest in sources.items():
        if ssh(builder, f"sha256sum {source}/{file}").split()[0] != digest:
            raise ValueError(f"Builder source differs from the proposal input for {file}")
    image = ssh(builder, "docker inspect -f '{{.Image}}' tf-native-root-cause-build").strip()
    if not image.startswith("sha256:") or len(image) != 71 or any(c not in "0123456789abcdef" for c in image[7:]):
        raise ValueError("Could not pin historical build image")
    write_json(out / "recipe.json", {"builder": builder, "image": image, "work": work,
               "source": source, "patch_sha256": hashlib.sha256(patch).hexdigest()})
    ssh(builder, f"umask 077; mkdir {root} && cp -r --reflink=auto {source} {root}/src", timeout=120)
    subprocess.run(["/usr/bin/ssh", "-o", "BatchMode=yes", builder, f"cd {root}/src && git apply -"], input=patch, check=True)
    command = (f'docker run --rm --network none --cpus 3 --memory 4g -v "$HOME/{root}:/work" '
               f"--entrypoint /bin/sh {image} -c 'cd /work/src && /opt/zig/zig build "
               "-Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast "
               "--prefix /work/candidate-out -j2 native serving-rank'")
    with (out / "build.log").open("wb") as log:
        subprocess.run(["/usr/bin/ssh", "-o", "BatchMode=yes", builder, command], stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    return stage_build(cfg, work, proposal / "candidate.patch", out / "builds.json",
                       verify_grouped_prefill=meta.get("verify_grouped_prefill", False))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "propose", "compose", "build", "compare", "audit-drafts"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("domains/spark/engine-config.json"))
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--profile", type=Path, help="Engine settings shared by all arms")
    parser.add_argument("--candidate-profile", type=Path, help="Optional engine settings for the candidate comparison arm")
    parser.add_argument("--lane-binary", help="SHA256 of an instrumented lane executable staged on both ranks")
    parser.add_argument("--reference", type=Path, help="Directory of the reference phase replay")
    parser.add_argument("--timings", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--proposal", type=Path)
    parser.add_argument("--parent-proposal", type=Path, help="Reviewed base package for a child source edit")
    parser.add_argument("--feedback", default="")
    parser.add_argument("--target", choices=("decode", "grouped-prefill-hotspot", "prefill-gather", "prefill-batch", "prefill-output-projection", "prefill-gate-up", "prefill-sparse-gate", "draft-horizon", "draft-width-by-demand", "draft-span", "prefill-admission", "wide-verify"), default="decode")
    parser.add_argument("--previous", type=Path, help="Completed code experiment for train/validation feedback")
    parser.add_argument("--builds", type=Path)
    parser.add_argument("--parent-builds", type=Path, help="Compare with the candidate binaries from a prior build")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    required = {"audit-drafts": ("timings", "reference"), "profile": ("profile", "tasks"), "propose": ("timings", "source"),
                "compose": ("parent_proposal", "proposal", "source"), "build": ("proposal",),
                "compare": ("tasks", "profile", "builds")}
    for name in required[args.stage]:
        if getattr(args, name) is None:
            parser.error(f"{args.stage} needs --{name}")
    def load(path):
        return json.loads(path.read_text())
    if args.stage == "audit-drafts":
        from .draft_audit import audit_windows
        return write_json(args.out, audit_windows(args.timings, args.reference))
    if args.stage == "compose":
        return compose_patch(args.parent_proposal, args.proposal, args.source, args.out)
    cfg = load(args.config)
    with pair_lock():
        if args.stage == "profile":
            phase_profile(cfg, load(args.tasks)["train"], load(args.profile), args.out, args.lane_binary)
        elif args.stage == "propose":
            propose_patch(cfg, args.timings, args.source, args.out, args.feedback, args.previous, args.target)
        elif args.stage == "build":
            compile_patch(cfg, args.proposal, args.out)
        else:
            manifest = load(args.builds)
            if args.parent_builds:
                parent = load(args.parent_builds)
                manifest["parent"] = parent["candidate"]
                manifest["parent_verify_grouped_prefill"] = parent.get("verify_grouped_prefill", False)
            compare_builds(cfg, load(args.tasks), load(args.profile), manifest, args.out, args.repeats,
                           candidate_profile=load(args.candidate_profile) if args.candidate_profile else None)


if __name__ == "__main__":
    main()
