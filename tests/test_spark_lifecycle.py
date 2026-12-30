import copy
import json

import pytest

from spark_rsi.evolve import evolve


def test_resume_rejection_and_promotion(tmp_path, monkeypatch):
    cfg = {"baseline_policy": {"max_inflight": 1, "order": "fifo"}}
    tasks = {"train": [{"id": "train"}], "validation": [{"id": "validation"}], "test": [{"id": "SECRET"}]}
    monkeypatch.setattr("spark_rsi.evolve.fingerprint", lambda c, t: "fixed")
    calls = []

    def propose(c, incumbent, history, mode):
        assert "SECRET" not in json.dumps(history)
        return {"policy": {"max_inflight": 2 if not history else 4, "order": "fifo"},
                "hypothesis": "bounded test"}

    def compare(c, workload, incumbent, candidate, out, repeats):
        calls.append(copy.deepcopy((workload, incumbent, candidate)))
        return {"accept": candidate["max_inflight"] == 2}

    monkeypatch.setattr("spark_rsi.evolve.propose", propose)
    monkeypatch.setattr("spark_rsi.evolve.compare", compare)
    state = evolve(cfg, tasks, tmp_path, 1, 3, "llm")
    assert state["incumbent"]["max_inflight"] == 2
    assert len(calls) == 2  # train and validation
    state = evolve(cfg, tasks, tmp_path, 2, 3, "llm")
    assert len(calls) == 3  # completed round wasn't replayed
    assert calls[-1][1]["max_inflight"] == 2  # accepted change feeds next round
    assert state["incumbent"]["max_inflight"] == 2  # rejected change did not persist
    assert not state["history"][1]["accepted"]
    assert "SECRET" not in json.dumps(calls)
    assert json.loads((tmp_path / "best_policy.json").read_text())["max_inflight"] == 2
    monkeypatch.setattr("spark_rsi.evolve.fingerprint", lambda c, t: "changed")
    with pytest.raises(ValueError, match="changed"):
        evolve(cfg, tasks, tmp_path, 3, 3, "llm")


def test_stop_prevents_proposal(tmp_path, monkeypatch):
    (tmp_path / "STOP").touch()
    cfg = {"baseline_policy": {"max_inflight": 1, "order": "fifo"}}
    monkeypatch.setattr("spark_rsi.evolve.fingerprint", lambda c, t: "fixed")
    def forbidden(*args):
        pytest.fail("No model or benchmark call is allowed after STOP")
    monkeypatch.setattr("spark_rsi.evolve.propose", forbidden)
    assert evolve(cfg, {}, tmp_path, 2, 3, "llm")["history"] == []


def test_rollback_restores_policy_without_engine_call(tmp_path, monkeypatch):
    import spark_rsi.__main__ as cli
    cfg = tmp_path / "config.json"
    tasks = tmp_path / "tasks.json"
    cfg.write_text("{}")
    tasks.write_text("{}")
    baseline = {"max_inflight": 1, "order": "fifo"}
    state = {"baseline": baseline, "incumbent": {"max_inflight": 4, "order": "fifo"}, "history": [{"accepted": True}]}
    (tmp_path / "state.json").write_text(json.dumps(state))
    monkeypatch.setattr("sys.argv", ["spark_rsi", "rollback", "--config", str(cfg), "--tasks", str(tasks), "--out", str(tmp_path)])
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    cli.main()
    updated = json.loads((tmp_path / "state.json").read_text())
    assert updated["incumbent"] == baseline
    assert updated["history"] == state["history"]
    assert json.loads((tmp_path / "best_policy.json").read_text()) == baseline
