"""Bound the benefit of native alternative drafts on observed, unchanged target windows."""
import json
from pathlib import Path


def window_gain(primary, alternatives, future):
    """Count newly committable tokens, including the ordinary correction and EOS."""
    def committed(path):
        matched = next((i for i, (a, b) in enumerate(zip(path, future)) if a != b),
                       min(len(path), len(future)))
        return min(len(future), matched + 1)

    count = committed(primary)
    best = max((committed(path[:len(primary)]) for path in alternatives), default=count)
    return count, max(0, best - count), min(len(future), len(primary) + 1) - count


def audit_windows(run, reference):
    """Compare paired TP traces to a complete reference replay of the same requests."""
    def load(folder, name):
        return json.loads((Path(folder) / name).read_text())

    protocol = load(run, "protocol.json")
    origin = load(reference, "protocol.json")
    if any(protocol[key] != origin[key] for key in ("model", "inflight", "requests")):
        raise ValueError("Reference workload differs")
    ranks = load(run, "profile.json")
    requests = protocol["requests"]

    if not requests or len({q["name"] for q in requests}) != len(requests):
        raise ValueError("Expected distinct nonempty request set")

    def answers(profile):
        replies = [x for x in profile["head"] if "reply" in x]
        result = {x["name"]: x["reply"] for x in replies if x["reason"] == "stop" and x["reply"]}
        if len(result) != len(replies) or set(result) != {q["name"] for q in requests}:
            raise ValueError("Expected one naturally completed answer per request")
        return result

    gold = answers(load(reference, "profile.json"))
    if answers(ranks) != gold:
        raise ValueError("Candidate changed target output")
    sequences = [q["prompt"] + gold[q["name"]] for q in requests]

    def trace(role):
        windows = []
        forks = {}
        for row in ranks[role]:
            if "verified_slot" in row:
                windows.append((row["verified_slot"], row["q0"], row["ids"]))
            if "branch_slot" in row:
                key = row["branch_slot"], row["q0"]
                native, branch, j = row["native"], row["alternate"], row["fork"]
                slot, pos = key
                if (not 0 <= slot < len(sequences) or not 0 <= pos < len(sequences[slot]) or
                        row["anchor"] != sequences[slot][pos]):
                    raise ValueError("Native branch anchor differs from the reference")
                prior, choices = forks.setdefault(key, (native, {}))
                if (not 0 <= j < len(native) or len(native) != len(branch) or j in choices or
                        native != prior or native[:j] != branch[:j] or native[j] == branch[j]):
                    raise ValueError("Invalid native fork")
                choices[j] = branch
        if not windows or not forks or any(len(ids) != len(paths) for ids, paths in forks.values()):
            raise ValueError("Incomplete branch or verification trace")
        return windows, forks

    windows, forks = trace("head")
    if (windows, forks) != trace("worker"):
        raise ValueError("Tensor-parallel traces disagree")
    positions = [len(q["prompt"]) for q in requests]
    total = extra = perfect = 0
    for slot, q0, ids in windows:
        if not 0 <= slot < len(sequences) or q0 != positions[slot] or not ids:
            raise ValueError("Verification window does not continue the observed stream")
        seq = sequences[slot]
        if q0 >= len(seq) - 1 or ids[0] != seq[q0]:
            raise ValueError("Pending token differs from the reference")
        if len(ids) > 1 and (slot, q0) not in forks:
            raise ValueError("Missing native alternatives for verified window")
        paths = forks.get((slot, q0), ([], {}))[1].values()
        count, gain, ideal = window_gain(ids[1:], paths, seq[q0 + 1:])
        positions[slot] += count
        total += count
        extra += gain
        perfect += ideal
    if positions != [len(seq) - 1 for seq in sequences]:
        raise ValueError("Verification trace does not reach every final token")
    return {"requests": len(requests), "windows": len(windows), "post_prefill_committed": total,
            "rank2_extra_upper_at_observed_width": extra, "perfect_extra_upper_at_observed_width": perfect}
