import io
import json
from pathlib import Path

import pytest

from spark_rsi import bench, engine_code as code, engine_evolve


@pytest.mark.parametrize("reject, visited, recommendation", [
    ("train", ["train"], "original"),
    ("test", ["train", "validation", "test"], "original"),
    (None, ["train", "validation", "test"], "candidate"),
])
@pytest.mark.parametrize("with_parent", [False, True])
def test_code_promotion_requires_independent_audit_and_restore(tmp_path, monkeypatch, reject, visited, recommendation, with_parent):
    phases, restored = [], []
    hashes = {"head": "a", "worker": "b"}
    switches = []
    class Controller:
        nodes = [("head", "head"), ("worker", "worker")]
        def __init__(self, cfg, out): pass
        def __enter__(self): return self
        def __exit__(self, *exc): restored.append(True)
        def switch(self, profile, variant): switches.append((profile, variant))

    tasks = {s: [{"id": s, "prompt": s}] for s in ("train", "validation", "regression", "test")}
    sample = {"faults": [], "metrics": {"quality_pass_rate": 1},
              "rows": [{"id": "regression", "text": "ok", "usage": {"completion_tokens": 1}, "engine": {"token_sha": "x"}}]}
    def compare(ctrl, cfg, tasks, original, candidate, out, repeats):
        phases.append(out.name)
        ctrl.apply(original)
        ctrl.apply(candidate)
        return {"accept": out.name != reject}

    monkeypatch.setattr(code, "CodeController", Controller)
    monkeypatch.setattr(code, "ssh", lambda host, cmd: f"{hashes[host]} proc\n{hashes[host]} file")
    monkeypatch.setattr(bench, "benchmark", lambda *args: sample)
    monkeypatch.setattr(engine_evolve, "compare_engines", compare)
    manifest = {"original": hashes, "candidate": hashes}
    if with_parent:
        manifest["parent"] = hashes
    state = code.compare_builds({"engine_client_policy": {}}, tasks, {"round_rows": 16}, manifest,
                                tmp_path / "experiment", candidate_profile={"round_rows": 20})
    assert phases == visited and restored == [True]
    assert switches[0] == ({"round_rows": 16}, hashes if with_parent else "original")
    assert switches[1] == ({"round_rows": 20}, hashes)
    if with_parent and recommendation == "original":
        recommendation = "parent"
    assert state["status"] == "restored" and state["recommended"] == recommendation


def test_code_rejects_shared_prompts_even_if_ids_differ(tmp_path):
    tasks = {s: [{"id": s, "prompt": "identical"}] for s in ("train", "validation", "regression", "test")}
    with pytest.raises(ValueError, match="Disjoint"):
        code.compare_builds({}, tasks, {}, {}, tmp_path / "invalid")


def test_proposer_sees_previous_patch_without_test_data(tmp_path, monkeypatch):
    source = tmp_path / "zig/src/families/dsv41/exl3_experts.zig"
    source.parent.mkdir(parents=True)
    source.write_text("pub fn decodeLaunches() void {\n    dispatch(4);\n}\ntest \"fixture\" {}\n")
    timings = tmp_path / "timings.json"
    timings.write_text(json.dumps({"head": [{"phases_ms": {"expert_gate_up": 20, "expert_down": 11}}]}))
    previous = tmp_path / "previous"
    previous.mkdir()
    (previous / "build-manifest.json").write_text(json.dumps({"patch_sha256": "abc", "source_diff": "prior edit"}))
    (previous / "decision.json").write_text(json.dumps({"train": {"accept": True},
        "validation": {"accept": True}, "test": {"reason": "hidden audit feedback"}}))

    train = previous / "train"
    train.mkdir()
    sample = {"metrics": {"elapsed_s": 1.75}, "rows": [
        {"ok": True, "engine": {"prefill_seconds": 0.5}, "ttft_s": 0.5, "e2e_s": 1.25},
        {"ok": True, "engine": {"prefill_seconds": 0.8}, "ttft_s": 0.75, "e2e_s": 1.25},
    ]}
    (train / "0-baseline.json").write_text(json.dumps(sample))
    groups = [{"requests": 2, "input_rows": 40}]
    (train / "0-candidate.json").write_text(json.dumps({**sample, "prefill_groups": groups}))
    (train / "1-baseline.json").write_text(json.dumps(sample))

    def respond(url, payload, timeout):
        prompt = payload["messages"][0]["content"]
        assert "prior edit" in prompt and "hidden audit feedback" not in prompt
        evidence = json.loads(prompt[prompt.index('{"timings":'):])
        pairs = evidence["previous_trial"]["paired_training_seconds"]
        assert len(pairs) == 1 and pairs[0]["candidate"].pop("prefill_groups") == groups
        assert pairs[0]["baseline"] == pairs[0]["candidate"]
        assert pairs[0]["candidate"] == {"burst_s": 1.75, "longest_request_prefill_s": 0.8,
                                         "longest_after_first_content_s": 0.75}
        edit = {"old": "dispatch(4)", "new": "dispatch(3)", "hypothesis": "reduce blocks"}
        return io.StringIO(json.dumps({"choices": [{"message": {"content": json.dumps(edit)}}]}))

    monkeypatch.setattr(code, "http_json", respond)
    out = tmp_path / "proposal"
    code.propose_patch({"model": "local", "endpoint": "http://localhost"}, timings, tmp_path, out, previous=previous)
    assert json.loads((out / "proposal.json").read_text())["phase"] == "expert_gate_up"
    assert "+    dispatch(3)" in (out / "candidate.patch").read_text()


def test_prefill_target_uses_prefill_timing_and_only_edits_gather(tmp_path, monkeypatch):
    name = "zig/src/families/dsv41/prompt.zig"
    source = tmp_path / name
    source.parent.mkdir(parents=True)
    source.write_text("pub fn gather(e: E) void {\n    baseline();\n}\n"
                      "/// Layer `li`'s FFN mixes\nfn other() void { baseline(); }\n")
    timings = tmp_path / "phases.json"
    timings.write_text(json.dumps({"head": [{"phases_ms": {"expert_gate_up": 27}},
                                             {"prefill_phases_ms": {"gather_a": 45, "moe": 28}}]}))
    edit = {"old": "baseline();", "new": "candidate();", "hypothesis": "use the existing gather"}
    def respond(*args):
        return io.StringIO(json.dumps({"choices": [{"message": {"content": json.dumps(edit)}}]}))
    monkeypatch.setattr(code, "http_json", respond)
    out = tmp_path / "proposal"
    code.propose_patch({"model": "local", "endpoint": ""}, timings, tmp_path, out, target="prefill-gather")
    result = json.loads((out / "proposal.json").read_text())
    assert result["file"] == name and result["phase"] == "gather_a"
    assert (out / "candidate.patch").read_text().count("+    candidate();") == 1


@pytest.mark.parametrize("bad_field, value, reason", [
    ("different_words", 1, "reproduce native outputs"),
    ("nonfinite", 1, "reproduce native outputs"),
    ("compared_words", 0, "reproduce native outputs"),
    ("paired_speedups", [0.9, 1], "did not benefit"),
])
def test_batch_proposal_requires_correctness_and_speed_on_both_ranks(tmp_path, bad_field, value, reason):
    report = {}
    for role in ("head", "worker"):
        report[role] = {arm: {"different_words": 0, "nonfinite": 0, "compared_words": 100,
                             "median_ms": 2 if arm == "separate" else 1} for arm in ("separate", "joined")}
        report[role]["paired_speedups"] = [2, 2]
    if bad_field == "paired_speedups":
        report["worker"][bad_field] = value
    else:
        report["worker"]["joined"][bad_field] = value
    path = tmp_path / "timings.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=reason):
        code.propose_patch({}, path, tmp_path, tmp_path / "proposal", target="prefill-batch")


@pytest.mark.parametrize("invalid", ["digest", "omitted_path", "source_drift"])
def test_reviewed_group_patch_checked_before_remote_build(tmp_path, monkeypatch, invalid):
    package = Path(__file__).resolve().parents[1] / "domains/spark/patches/grouped-prefill"
    meta = json.loads((package / "proposal.json").read_text())
    proposal = tmp_path / "proposal"
    proposal.mkdir()
    (proposal / "candidate.patch").write_bytes((package / "candidate.patch").read_bytes())
    if invalid == "digest":
        meta["patch_sha256"] = ""
    if invalid == "omitted_path":
        meta["source_files"].pop(next(iter(meta["source_files"])))
    (proposal / "proposal.json").write_text(json.dumps(meta))
    seen = []
    def remote(host, cmd):
        assert cmd.startswith("sha256sum ")
        seen.append(cmd)
        return "mismatch input"
    monkeypatch.setattr(code, "ssh", remote)
    with pytest.raises(ValueError, match="digest|paths|source differs"):
        code.compile_patch({"hosts": ["head", "worker"]}, proposal, tmp_path / "build")
    assert bool(seen) == (invalid == "source_drift")


@pytest.mark.parametrize("worker", [[], [{"group_prefill": 2, "input_rows": 99}]])
def test_group_dispatch_requires_new_matching_events_on_both_ranks(tmp_path, monkeypatch, worker):
    from types import SimpleNamespace
    group = {"group_prefill": 3, "input_rows": 317}
    before = {"head": [group], "worker": [group]}
    after = {"head": [group, group], "worker": [group, *worker]}
    snapshots = iter([before, after])
    monkeypatch.setattr(code, "grouped_dispatch", lambda nodes: next(snapshots))
    monkeypatch.setattr(bench, "benchmark", lambda *args: {})
    with pytest.raises(RuntimeError, match="both ranks"):
        code.measure_grouped({}, [{"id": "sample"}], {}, SimpleNamespace(variant={}, nodes=[]), tmp_path)


def test_wide_verify_proposal_needs_the_missing_shape_on_both_ranks(tmp_path):
    evidence = {role: {"kernel": "_rowmm_parts", "rows": 18, "error": "MissingTritonVariant"}
                for role in ("head", "worker")}
    evidence["worker"]["rows"] = 16
    timings = tmp_path / "timings.json"
    timings.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="missing wide routing kernel on both ranks"):
        code.propose_patch({}, timings, tmp_path, tmp_path / "proposal", target="wide-verify")


def test_gate_up_proposal_requires_both_ranks_to_agree(tmp_path):
    burst = {role: [{"rows": 30, "ms": {"gate_up": gate, "attention": 3}}]
             for role, gate in (("head", 4), ("worker", 2))}
    timings = tmp_path / "groups.json"
    timings.write_text(json.dumps([burst]))
    with pytest.raises(ValueError, match="worker did not identify gate/up"):
        code.propose_patch({}, timings, tmp_path, tmp_path / "proposal", target="prefill-gate-up")


@pytest.mark.parametrize("other,reason", [
    ([{"requests": 3, "rows": 288}], "matching"),
    ([{"requests": 4, "rows": 320}], "multiple prefill groups"),
])
def test_admission_proposal_requires_split_bursts_on_both_ranks(tmp_path, other, reason):
    path = tmp_path / "groups.json"
    path.write_text(json.dumps([{"head": [{"requests": 4, "rows": 320}], "worker": other}]))
    with pytest.raises(ValueError, match=reason):
        code.propose_patch({}, path, tmp_path, tmp_path / "proposal", target="prefill-admission")


@pytest.mark.parametrize("drift", [False, True])
def test_compose_verifies_exact_parent_and_reconstructs_deployed_diff(tmp_path, drift):
    from hashlib import sha256
    name = 'zig/src/core/lane_host.zig'
    raw = tmp_path / 'raw'
    (raw / name).parent.mkdir(parents=True)
    (raw / name).write_text('first\n')
    for dirname, before, after in [('parent', 'first', 'second'), ('child', 'second', 'third')]:
        path = tmp_path / dirname
        path.mkdir()
        diff = f'--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-{before}\n+{after}\n'.encode()
        (path / 'candidate.patch').write_bytes(diff)
        digest = sha256((before + '\n').encode()).hexdigest()
        if dirname == 'parent':
            meta = {'source_files': {name: digest}, 'patch_sha256': sha256(diff).hexdigest()}
        else:
            meta = {'file': name, 'source_sha256': 'stale' if drift else digest, 'phase': 'phase', 'hypothesis': 'edit'}
        (path / 'proposal.json').write_text(json.dumps(meta))
    out = tmp_path / 'combined'
    args = (tmp_path / 'parent', tmp_path / 'child', raw, out)
    if drift:
        with pytest.raises(ValueError, match='Child source differs'):
            code.compose_patch(*args)
        assert not out.exists()
    else:
        code.compose_patch(*args)
        assert '-first\n+third\n' in (out / 'candidate.patch').read_text()
        assert json.loads((out / 'proposal.json').read_text())['patch_sha256'] == sha256((out / 'candidate.patch').read_bytes()).hexdigest()


def test_sparse_gate_proposal_requires_identical_finite_down_outputs_on_both_ranks(tmp_path):
    replay = {role: {kb: {'ms': 1 if kb == '0' else 2, 'words': 10, 'different': 0, 'nonfinite': 0}
                     for kb in ('0', '2', '6')} for role in ('head', 'worker')}
    replay['worker']['6']['different'] = 1
    path = tmp_path / 'report.json'
    path.write_text(json.dumps({'routed_row_histogram': [6, 3, 2, 1, 1], 'ranks': replay}))
    with pytest.raises(ValueError, match='worker did not confirm'):
        code.propose_patch({}, path, tmp_path, tmp_path / 'proposal', target='prefill-sparse-gate')


def test_wide_draft_needs_correct_prefixes_beyond_native_capacity(tmp_path):
    path = tmp_path / 'shadow.json'
    path.write_text(json.dumps({k: {'count': 36, 'calls_over_five': 0, 'draft_ms': 80,
                                    'wide_matches': 150, 'actual_width_native_matches': 141} for k in ('6','8')}))
    with pytest.raises(ValueError, match='No observed improvement'):
        code.propose_patch({}, path, tmp_path, tmp_path / 'proposal', target='draft-horizon')


def test_demand_based_draft_requires_short_passes_on_both_ranks(tmp_path):
    path = tmp_path / 'evidence.json'
    short = {'native_requested': 3, 'streams': 4, 'passes': 2}
    path.write_text(json.dumps({'native_trace': {'head': [short], 'worker': []}, 'wide_prefix': 9}))
    with pytest.raises(ValueError, match='matching native short passes'):
        code.propose_patch({}, path, tmp_path, tmp_path / 'proposal', target='draft-width-by-demand')


def test_grouped_prefill_clock_requires_matching_ranks_and_reconciled_intervals():
    row = {"inputs": 4, "events": 1203, "prefill_clock_rows": 414, "total_ms": 30,
           "exclusive_ms": [1, 2, 0, 1, 6, 2, 1, 1, 13, 2, 1]}
    assert code.grouped_prefill_summary({"head": [], "worker": []}) == {}
    summary = code.grouped_prefill_summary({"head": [row, row], "worker": [row, row]})
    assert summary["head"]["prefill_ms"] == 60 and summary["worker"]["exclusive_ms"]["experts"] == 26
    with pytest.raises(ValueError, match="both ranks|Both ranks"):
        code.grouped_prefill_summary({"head": [row], "worker": []})
    with pytest.raises(ValueError, match="reconcile"):
        code.grouped_prefill_summary({"head": [row], "worker": [{**row, "total_ms": 15}]})


def test_grouped_prefill_proposal_uses_warm_expert_time(tmp_path, monkeypatch):
    dst = tmp_path / "zig/src/families/dsv41/exl3_experts.zig"
    dst.parent.mkdir(parents=True)
    dst.write_text("pub fn promptBatch() void { operate(1); }\npub fn decode() void {}\n")
    base = dict(inputs=4, prefill_clock_rows=211, events=1203)
    cold = dict(base, total_ms=100, exclusive_ms=[100] + [0] * 10, warm_rep=0)
    warm = dict(base, total_ms=20, exclusive_ms=[0] * 8 + [20, 0, 0], warm_rep=1)
    rows = [cold, warm, {**warm, "warm_rep": 2}, {"warm_logits_words": 100}]
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"head": rows, "worker": rows}))
    def respond(url, payload, timeout):
        prompt = payload["messages"][0]["content"]
        assert "Target the measured experts interval" in prompt
        evidence = json.loads(prompt[prompt.index('{"timings":'):])
        assert evidence["timings"]["head"]["prefill_ms"] == 40
        assert evidence["timings"]["head"]["exclusive_ms"]["setup"] == 0
        patch = {"old": "operate(1)", "new": "operate(2)", "hypothesis": "reduce expert overhead"}
        return io.StringIO(json.dumps({"choices": [{"message": {"content": json.dumps(patch)}}]}))
    monkeypatch.setattr(code, "http_json", respond)
    code.propose_patch({"model": "local", "endpoint": "http://localhost"}, path, tmp_path,
                       tmp_path / "proposal", target="grouped-prefill-hotspot")
    path.write_text(json.dumps({"head": [cold], "worker": [cold]}))
    with pytest.raises(ValueError, match="warm"):
        code.propose_patch({}, path, tmp_path, tmp_path / "cold-proposal", target="grouped-prefill-hotspot")


def test_fill_counter_requires_real_single_pass_measurements():
    preamble = '"profiler__replayer_passes","lts__d_sectors_fill_sysmem.sum"\n"pass","sector"\n'
    assert code.valid_fill_counters(preamble + '"1","2098000"\n')
    for body in ('', '"1","n/a"\n', '"4","2098000"\n', '"1","0"\n'):
        assert not code.valid_fill_counters(preamble + body)


def test_span_proposal_requires_observed_prefix_improvement(tmp_path):
    evidence = tmp_path / "prefixes.json"
    evidence.write_text(json.dumps({"summary": {"copy": {
        "starts": 4, "changed": 1, "native": 9, "span": 9
    }}}))
    with pytest.raises(ValueError, match="No measured gain"):
        code.propose_patch({}, evidence, tmp_path, tmp_path / "proposal", target="draft-span")


@pytest.mark.parametrize("change", ["correct", "wrong_tokens", "another_hotspot", "one_replay"])
def test_output_projection_requires_repeated_correct_rank_measurements(tmp_path, monkeypatch, change):
    name = "zig/src/families/dsv41/prompt.zig"
    source = tmp_path / name
    source.parent.mkdir(parents=True)
    source.write_text("    // wo_a:\n    old_path();\n}\n/// kv_source_update\n")
    sample = {"ms": {"small_expert": 320, "query": 63, "output": 75},
              "predictions": [{"different": 0, "positions": 33}]}
    ranks = [{role: json.loads(json.dumps(sample)) for role in ("head", "worker")} for _ in range(2)]
    if change == "wrong_tokens":
        ranks[1]["worker"]["predictions"][0]["different"] = 1
    if change == "another_hotspot":
        ranks[1]["head"]["ms"]["query"] = 76
    if change == "one_replay":
        ranks.pop()
    profile = tmp_path / "timings.json"
    profile.write_text(json.dumps({"replays": ranks}))
    out = tmp_path / "proposal"
    def propose():
        code.propose_patch({"endpoint": "local", "model": "optimizer"}, profile, tmp_path, out,
                           target="prefill-output-projection")
    if change != "correct":
        with pytest.raises(ValueError):
            propose()
        return
    def respond(url, payload, timeout):
        assert "wo_a" in payload["messages"][0]["content"]
        edit = {"hypothesis": "try grouped", "old": "old_path()", "new": "grouped_path()"}
        return io.StringIO(json.dumps({"choices": [{"message": {"content": json.dumps(edit)}}]}))
    monkeypatch.setattr(code, "http_json", respond)
    propose()
    assert json.loads((out / "proposal.json").read_text())["phase"] == "prefill_output_projection"
