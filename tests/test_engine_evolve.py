import io
import json
import sys
from types import SimpleNamespace

import pytest

import spark_rsi.engine_evolve as ee


BASE = {"parallel": 8, "drafts": 1, "graphs": 1}
CAND = {"parallel": 4, "drafts": 1, "graphs": 1}


@pytest.fixture
def setup(monkeypatch):
    controllers = []

    class Controller:
        def __init__(self, cfg, out):
            self.baseline = dict(BASE)
            self.applied = []
            self.restored = False
            controllers.append(self)

        def __enter__(self):
            return self

        def apply(self, profile):
            self.applied.append(dict(profile))

        def __exit__(self, *exc):
            self.restored = True

    monkeypatch.setitem(sys.modules, "spark_rsi.engine", SimpleNamespace(EngineController=Controller))
    monkeypatch.setattr(ee, "fingerprint", lambda *a: "fixed")
    cfg = {"baseline_policy": {"max_inflight": 1, "order": "fifo"},
           "engine_client_policy": {"max_inflight": 2, "order": "fifo"}, "minimum_gain": .1}
    tasks = {split: [{"id": split}] for split in ("train", "validation", "test")}
    return cfg, tasks, controllers


def test_accepted_engine_and_independent_audit_restore_production(setup, monkeypatch, tmp_path):
    cfg, tasks, controllers = setup
    seen = []

    def compare(ctrl, cfg, items, old, new, out, repeats):
        seen.append(items[0]["id"])
        return {"accept": True}

    monkeypatch.setattr(ee, "compare_engines", compare)
    state = ee.run_engine_evolution(cfg, tasks, tmp_path, mode="grid")
    assert seen == ["train", "validation", "test"]
    assert state["recommended"] == CAND
    assert state["status"] == "restored"
    assert controllers[0].restored
    assert json.loads((tmp_path / "recommended-engine-profile.json").read_text()) == CAND
    assert "test" not in json.dumps(state["history"])
    with pytest.raises(ValueError, match="already exists"):
        ee.run_engine_evolution(cfg, tasks, tmp_path, mode="grid")


def test_failed_audit_keeps_original_recommendation(setup, monkeypatch, tmp_path):
    cfg, tasks, controllers = setup
    monkeypatch.setattr(ee, "compare_engines", lambda c, f, items, *a: {"accept": items[0]["id"] != "test"})
    state = ee.run_engine_evolution(cfg, tasks, tmp_path, mode="grid")
    assert state["history"][0]["accepted"]
    assert not state["audit"]["accept"]
    assert state["recommended"] == BASE
    assert controllers[0].restored


def test_continue_only_from_audited_seed_on_matching_engine(tmp_path):
    cfg = {"engine_seed_run": str(tmp_path)}
    original = {"image": "a", "config_sha256": "b"}
    ctrl = SimpleNamespace(baseline=BASE, originals={"head": original, "worker": original})
    tasks = {"test": [{"id": "fresh"}]}
    state = {"status": "restored", "audit": {"accept": True}, "recommended": CAND,
             "incumbent": CAND, "retired_audit_ids": ["older"]}
    ee.write_json(tmp_path / "engine-state.json", state)
    ee.write_json(tmp_path / "engine-manifest.json", {"config": cfg})
    ee.write_json(tmp_path / "engine-transaction.json", {"phase": "restored", "originals": ctrl.originals})
    ee.write_json(tmp_path / "engine-audit/0-baseline.json", {"rows": [{"id": "used"}]})
    assert ee.starting_profile(cfg, ctrl, tasks) == (CAND, ["older", "used"])
    with pytest.raises(ValueError, match="Retire"):
        ee.starting_profile(cfg, ctrl, {"train": [{"id": "older"}]})
    with pytest.raises(ValueError, match="Seed protocol changed"):
        ee.starting_profile({**cfg, "minimum_gain": 0.2}, ctrl, tasks)
    ctrl.originals = {**ctrl.originals, "head": {**original, "image": "changed"}}
    with pytest.raises(ValueError, match="Seed engine changed"):
        ee.starting_profile(cfg, ctrl, tasks)


def test_candidate_error_rejects_and_reapplies_incumbent(setup, monkeypatch, tmp_path):
    cfg, tasks, controllers = setup

    def fail(*args):
        raise ee.EngineTrialError("candidate", "quality failed")

    monkeypatch.setattr(ee, "compare_engines", fail)
    state = ee.run_engine_evolution(cfg, tasks, tmp_path, mode="grid")
    assert not state["history"][0]["accepted"]
    assert state["recommended"] == BASE
    assert controllers[0].applied[-1] == BASE
    assert controllers[0].restored


def test_baseline_error_aborts_and_restores(setup, monkeypatch, tmp_path):
    cfg, tasks, controllers = setup

    def fail(*args):
        raise ee.EngineTrialError("baseline", "not ready")

    monkeypatch.setattr(ee, "compare_engines", fail)
    with pytest.raises(ee.EngineTrialError):
        ee.run_engine_evolution(cfg, tasks, tmp_path, mode="grid")
    assert controllers[0].restored
    state = json.loads((tmp_path / "engine-state.json").read_text())
    assert state["status"] == "failed" and state["recommended"] == BASE


@pytest.mark.parametrize("floor", [0, .1])
def test_comparison_restarts_actual_profiles_with_fixed_client(setup, monkeypatch, tmp_path, floor):
    cfg, _, controllers = setup
    cfg["minimum_gain"] = floor
    controller = sys.modules["spark_rsi.engine"].EngineController(cfg, tmp_path)
    seen = []

    def bench(cfg, tasks, policy):
        seen.append(dict(policy))
        return {"faults": [], "profile": controller.applied[-1]}

    monkeypatch.setattr(ee, "benchmark", bench)
    def gate(a, b, threshold, *, require_token_sha, use_mean_gain):
        assert threshold == floor and use_mean_gain == (floor == 0)
        return {"accept": require_token_sha}

    monkeypatch.setattr(ee, "gate", gate)
    ee.compare_engines(controller, cfg, [], BASE, CAND, tmp_path, 2)
    assert controller.applied == [BASE, CAND, CAND, BASE]
    assert seen == [cfg["engine_client_policy"]] * 4
    assert (tmp_path / "decision.json").exists()


@pytest.mark.parametrize("profile", [{**BASE, "graphs": True}, {**BASE, "parallel": 16},
                                      {**BASE, "shell": "restart"}, {"parallel": 4}])
def test_allowlist_rejects_invalid_profile(profile):
    with pytest.raises(ValueError):
        ee.validate_profile(profile)


def test_llm_cannot_change_multiple_fields(monkeypatch):
    cfg = {"endpoint": "http://localhost", "model": "test", "timeout_s": 1}
    output = {"profile": {"parallel": 4, "drafts": 0, "graphs": 1}, "hypothesis": "two edits"}
    raw = {"choices": [{"message": {"content": json.dumps(output)}}]}
    monkeypatch.setattr(ee, "http_json", lambda *a: io.BytesIO(json.dumps(raw).encode()))
    with pytest.raises(ValueError, match="Invalid engine proposal"):
        ee.engine_proposal(cfg, BASE, [], "llm")


def test_focused_search_uses_previous_rejection(monkeypatch):
    cfg = {"endpoint": "http://localhost", "model": "test", "timeout_s": 1,
           "engine_search_fields": ["drafts", "graphs"], "minimum_gain": .1}
    drafts_off = {**BASE, "drafts": 0}
    graphs_off = {**BASE, "graphs": 0}
    history = [{"proposal": {"profile": drafts_off}, "accepted": False,
                "train": {"accept": False, "mean_gain": -.38}}]

    def propose(url, body, timeout):
        context = json.loads(body["messages"][0]["content"].split("\n")[-1])
        assert context == {"incumbent": BASE, "candidates": [graphs_off], "history": history}
        answer = {"profile": graphs_off, "hypothesis": "Compare goodput with graphs disabled"}
        response = {"choices": [{"message": {"content": json.dumps(answer)}}]}
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(ee, "http_json", propose)
    assert ee.engine_proposal(cfg, BASE, history, "llm")["profile"] == graphs_off
    history.append({"proposal": {"profile": graphs_off}, "accepted": False})
    assert ee.engine_proposal(cfg, BASE, history, "llm") is None


def test_split_overlap_refused_before_remote_call(setup, tmp_path):
    cfg, tasks, controllers = setup
    tasks["test"] = tasks["train"]
    with pytest.raises(ValueError, match="disjoint"):
        ee.run_engine_evolution(cfg, tasks, tmp_path)
    assert not controllers
