import copy
import json
from pathlib import Path

import pytest

from spark_rsi import engine as controller
from spark_rsi import engine_remote as remote


BASE = {"parallel": 8, "drafts": 1, "graphs": 1}


def original(role="head"):
    command = (["tensorfold-native", "serve", "/model", "--parallel", "8", "--context", "1048576"]
               if role == "head" else ["tf-dsv41-lanes", "/model", "--streams", "8", "--drafts", "1", "--graphs", "1"])
    return {"Id": role + "-original", "Image": "sha256:" + role, "Name": "/" + remote.NAME,
            "State": {"Running": True},
            "Config": {"Cmd": command, "Env": ["TF_DS_STREAMS=8", "TF_DS_GRAPHS=1", "UNRELATED=a=b"],
                       "Image": "mutable-shared-tag", "Labels": {"original": "yes"}, "Entrypoint": ["/entrypoint.sh"]},
            "HostConfig": {"NetworkMode": "host", "IpcMode": "host", "AutoRemove": False,
                           "Binds": ["/model:/model:ro"], "RestartPolicy": {"Name": "no"}}}


@pytest.mark.parametrize("role", ["head", "worker"])
def test_payload_changes_only_allowlisted_settings_and_keeps_image(role):
    before = original(role)
    frozen = copy.deepcopy(before)
    profile = {"parallel": 4, "drafts": 0, "graphs": 0}
    payload = remote.create_payload(before, role, profile, "experiment1")
    assert before == frozen
    assert payload["Image"] == before["Image"]
    assert payload["HostConfig"] == before["HostConfig"]
    assert payload["Entrypoint"] == before["Config"]["Entrypoint"]
    assert payload["Labels"] == {"original": "yes", "spark-rsi.owner": "experiment1"}
    env = dict(item.split("=", 1) for item in payload["Env"])
    assert env["UNRELATED"] == "a=b"
    assert env["TF_DS_STREAMS"] == "4"
    assert remote.profile_of({"Config": payload}, role) == profile
    if role == "head":
        assert "--no-drafts" in payload["Cmd"]
        assert env["TF_DS_GRAPHS"] == "0"
        restored = remote.create_payload({**before, "Config": payload}, role, BASE, "experiment1")
        assert "--no-drafts" not in restored["Cmd"]


@pytest.mark.parametrize("profile", [
    {"parallel": True, "drafts": 1, "graphs": 1},
    {"parallel": 16, "drafts": 1, "graphs": 1},
    {"parallel": 4, "drafts": 1, "graphs": 1, "shell": "anything"},
    {"parallel": 4, "drafts": 1},
])
def test_invalid_profile_is_rejected(profile):
    with pytest.raises(ValueError):
        remote.validate(profile)


@pytest.mark.parametrize("role", ["head", "worker"])
def test_fixed_draft_depth_round_trip_and_reset(role):
    fixed = {**BASE, "fix_k": 4}
    node = original(role)
    payload = remote.create_payload(node, role, fixed, "experiment1")
    assert remote.profile_of({"Config": payload}, role) == fixed
    restored = remote.create_payload({**node, "Config": payload}, role, BASE, "experiment1")
    assert remote.profile_of({"Config": restored}, role) == BASE
    with pytest.raises(ValueError):
        remote.create_payload(node, role, {**BASE, "fix_k": True}, "experiment1")


def setup_remote(tmp_path, monkeypatch):
    root, watch = tmp_path / "remote", tmp_path / "watch"
    root.mkdir()
    watch.mkdir()
    monkeypatch.setattr(remote, "ROOT", root)
    monkeypatch.setattr(remote, "WATCH", watch)
    return root, watch


def test_remote_foreign_lease_prevents_all_docker_calls(tmp_path, monkeypatch):
    root, _ = setup_remote(tmp_path, monkeypatch)
    (root / "lease").mkdir()
    (root / "lease/owner").write_text("otherowner")
    def forbidden(*args, **kwargs):
        pytest.fail("No Docker call allowed without lease ownership")
    monkeypatch.setattr(remote, "api", forbidden)
    monkeypatch.setattr(remote, "inspect", forbidden)
    with pytest.raises(RuntimeError, match="does not own"):
        remote.main({"token": "ours", "role": "head", "action": "stop"})
    assert (root / "lease/owner").read_text() == "otherowner"


def test_invalid_prepare_does_not_rename_original(tmp_path, monkeypatch):
    root, _ = setup_remote(tmp_path, monkeypatch)
    state = root / "ours"
    state.mkdir()
    (root / "lease").mkdir()
    (root / "lease/owner").write_text("ours")
    container = original()
    container["State"]["Running"] = False
    (state / "original.json").write_text(json.dumps(container))
    monkeypatch.setattr(remote, "inspect", lambda *args: copy.deepcopy(container))
    calls = []
    monkeypatch.setattr(remote, "api", lambda *args: calls.append(args))
    with pytest.raises(ValueError):
        remote.main({"token": "ours", "role": "head", "action": "prepare", "profile": {"parallel": 16}})
    assert calls == []


def test_foreign_container_is_never_stopped(tmp_path, monkeypatch):
    root, _ = setup_remote(tmp_path, monkeypatch)
    (root / "ours").mkdir()
    (root / "lease").mkdir()
    (root / "lease/owner").write_text("ours")
    (root / "ours/original.json").write_text(json.dumps(original()))
    foreign = original()
    foreign["Id"] = "someone-elses-container"
    monkeypatch.setattr(remote, "inspect", lambda *args: foreign)
    calls = []
    monkeypatch.setattr(remote, "api", lambda *args: calls.append(args))
    with pytest.raises(RuntimeError, match="Foreign container"):
        remote.main({"token": "ours", "role": "head", "action": "stop"})
    assert calls == []


def test_release_preserves_preexisting_maintenance_marker(tmp_path, monkeypatch):
    root, watch = setup_remote(tmp_path, monkeypatch)
    state, lease = root / "ours", root / "lease"
    state.mkdir()
    lease.mkdir()
    (lease / "owner").write_text("ours")
    (watch / "optimization-maintenance").write_text("another-operation")
    (state / "maintenance.json").write_text(json.dumps({"owned": False}))
    remote.release(state, lease, "ours", "head")
    assert (watch / "optimization-maintenance").read_text() == "another-operation"
    assert not lease.exists()


def fake_controller(tmp_path, monkeypatch):
    cfg = {"hosts": ["head", "worker"], "model": "m"}
    engine = controller.EngineController(cfg, tmp_path)
    calls, states = [], {role: remote.summary(original(role), role) for role in ("head", "worker")}
    monkeypatch.setattr(controller, "preflight", lambda cfg: {})
    monkeypatch.setattr(controller, "health", lambda cfg: {"status": "ok", "live": {}})
    monkeypatch.setattr(engine, "wait_ready", lambda profile: {})
    monkeypatch.setattr(engine, "acquire_start_lock", lambda: None)
    monkeypatch.setattr(engine, "release_start_lock", lambda: None)
    def operation(host, role, action, **extra):
        calls.append((role, action))
        if action in ("snapshot", "status"):
            return copy.deepcopy(states[role])
        if action == "restore":
            states[role] = remote.summary(original(role), role)
        return {}
    monkeypatch.setattr(engine, "remote", operation)
    return engine, calls, states, operation


def test_restore_drains_active_requests_before_stopping_either_rank(tmp_path, monkeypatch):
    engine, calls, states, _ = fake_controller(tmp_path, monkeypatch)
    engine.originals = copy.deepcopy(states)
    engine.baseline = BASE
    activity = iter([{"connections": 1}, {"waiting": 1}, {}])
    monkeypatch.setattr(controller, "health", lambda cfg: {"live": next(activity)})
    waits = []
    def wait(seconds):
        assert not calls
        waits.append(seconds)
    monkeypatch.setattr(controller.time, "sleep", wait)
    engine.restore()
    assert waits == [2, 2]
    assert engine.phase == "restored"


def test_apply_failure_restores_original_pair_and_releases_leases(tmp_path, monkeypatch):
    engine, calls, states, operation = fake_controller(tmp_path, monkeypatch)
    def fail_prepare(host, role, action, **extra):
        if action == "prepare" and role == "worker":
            calls.append((role, action))
            raise RuntimeError("injected worker failure")
        return operation(host, role, action, **extra)
    monkeypatch.setattr(engine, "remote", fail_prepare)
    with pytest.raises(RuntimeError, match="worker failure"):
        with engine:
            engine.apply({"parallel": 4, "drafts": 1, "graphs": 1})
    assert engine.phase == "restored"
    assert calls[-8:] == [("head", "restore"), ("worker", "restore"),
                          ("worker", "start"), ("head", "start"),
                          ("head", "status"), ("worker", "status"),
                          ("worker", "release"), ("head", "release")]
    assert json.loads((tmp_path / "engine-transaction.json").read_text())["phase"] == "restored"


def test_restore_requires_exact_original_ids(tmp_path, monkeypatch):
    engine, calls, states, operation = fake_controller(tmp_path, monkeypatch)
    engine.originals = copy.deepcopy(states)
    engine.baseline = BASE
    states["head"]["id"] = "replacement-not-original"
    def wrong_restore(host, role, action, **extra):
        if action == "restore":
            calls.append((role, action))
            return {}
        return operation(host, role, action, **extra)
    monkeypatch.setattr(engine, "remote", wrong_restore)
    with pytest.raises(RuntimeError, match="not restored"):
        engine.restore()
    assert engine.phase == "restore_failed"
    assert not any(action == "release" for _, action in calls)
    assert json.loads((tmp_path / "engine-transaction.json").read_text())["phase"] == "restore_failed"


def test_deployment_lock_failure_prevents_snapshot_or_mutation(tmp_path, monkeypatch):
    engine, calls, _, _ = fake_controller(tmp_path, monkeypatch)
    def unavailable():
        raise RuntimeError("Could not acquire deployment start.lock")
    monkeypatch.setattr(engine, "acquire_start_lock", unavailable)
    with pytest.raises(RuntimeError, match="start.lock"):
        with engine:
            pytest.fail("Must not enter without the deployment lock")
    assert calls == []
    assert not (tmp_path / "engine-transaction.json").exists()


def test_snapshot_retry_returns_same_original_without_new_inspection(tmp_path, monkeypatch):
    root, watch = setup_remote(tmp_path, monkeypatch)
    calls = []
    def inspect(name):
        calls.append(name)
        return original()
    monkeypatch.setattr(remote, "inspect", inspect)
    request = {"token": "ours", "role": "head", "action": "snapshot"}
    first = remote.main(request)
    second = remote.main(request)
    assert first == second
    assert calls == [remote.NAME]
    assert (root / "lease/owner").read_text() == "ours"
    assert (watch / "optimization-maintenance").read_text() == "ours"
    assert (root / "ours/original.json").stat().st_mode & 0o777 == 0o600


def test_watchdog_lock_contention_cleans_lease_preserves_foreign_marker(tmp_path, monkeypatch):
    root, watch = setup_remote(tmp_path, monkeypatch)
    (watch / "optimization-maintenance").write_text("existing-maintenance")
    def busy(*args):
        raise BlockingIOError("watchdog already running")
    monkeypatch.setattr(remote.fcntl, "flock", busy)
    def forbidden(*args):
        pytest.fail("Must not inspect or mutate Docker after watchdog lock contention")
    monkeypatch.setattr(remote, "inspect", forbidden)
    monkeypatch.setattr(remote, "api", forbidden)
    with pytest.raises(BlockingIOError):
        remote.main({"token": "ours", "role": "head", "action": "snapshot"})
    assert not (root / "lease").exists()
    assert (watch / "optimization-maintenance").read_text() == "existing-maintenance"


@pytest.mark.parametrize("mutated", [False, True])
def test_abort_snapshot_releases_only_unmutated_original(tmp_path, monkeypatch, mutated):
    root, watch = setup_remote(tmp_path, monkeypatch)
    current = original()
    monkeypatch.setattr(remote, "inspect", lambda name: copy.deepcopy(current))
    remote.main({"token": "ours", "role": "head", "action": "snapshot"})
    if mutated:
        current["Id"] = "changed-container"
        with pytest.raises(RuntimeError, match="after engine mutation"):
            remote.main({"token": "ours", "role": "head", "action": "abort_snapshot"})
        assert (root / "lease/owner").read_text() == "ours"
        assert (watch / "optimization-maintenance").exists()
    else:
        assert remote.main({"token": "ours", "role": "head", "action": "abort_snapshot"})["released"]
        assert not (root / "lease").exists()
        assert not (watch / "optimization-maintenance").exists()
        # Lost cleanup response can be retried without touching Docker.
        assert remote.main({"token": "ours", "role": "head", "action": "abort_snapshot"})["released"]


def test_snapshot_response_loss_has_journal_and_abort(tmp_path, monkeypatch):
    engine, calls, _, operation = fake_controller(tmp_path, monkeypatch)
    released = []
    monkeypatch.setattr(engine, "release_start_lock", lambda: released.append(True))
    def response_lost(host, role, action, **extra):
        if action == "snapshot":
            journal = json.loads((tmp_path / "engine-transaction.json").read_text())
            assert journal["phase"] == "snapshotting"
            assert journal["token"] == engine.token
            calls.append((role, action))
            raise RuntimeError("SSH response lost")
        return operation(host, role, action, **extra)
    monkeypatch.setattr(engine, "remote", response_lost)
    with pytest.raises(RuntimeError, match="response lost"):
        with engine:
            pytest.fail("Cannot enter an unconfirmed snapshot transaction")
    assert calls == [("head", "snapshot"), ("head", "abort_snapshot")]
    assert released == [True]
    assert json.loads((tmp_path / "engine-transaction.json").read_text())["phase"] == "snapshot_failed"


def test_lost_deployment_lock_stops_apply_before_remote_call(tmp_path, monkeypatch):
    from types import SimpleNamespace
    engine, calls, _, _ = fake_controller(tmp_path, monkeypatch)
    engine.lock_process = SimpleNamespace(poll=lambda: 255)
    engine.current, engine.phase = BASE, "candidate_ready"
    with pytest.raises(RuntimeError, match="lock connection was lost"):
        engine.apply({"parallel": 4, "drafts": 1, "graphs": 1})
    assert calls == []


def test_recover_partial_snapshot_aborts_without_restarting(tmp_path, monkeypatch):
    engine, calls, _, _ = fake_controller(tmp_path, monkeypatch)
    record = {"token": "oldtransaction", "nodes": engine.nodes, "phase": "snapshot_failed",
              "originals": {"head": remote.summary(original(), "head")}, "baseline": None}
    (tmp_path / "engine-transaction.json").write_text(json.dumps(record))
    monkeypatch.setattr(controller, "EngineController", lambda cfg, out: engine)
    controller.recover(engine.cfg, tmp_path)
    assert calls == [("worker", "abort_snapshot"), ("head", "abort_snapshot")]
    final = json.loads((tmp_path / "engine-transaction.json").read_text())
    assert final["token"] == "oldtransaction" and final["phase"] == "restored"


def test_lost_final_release_response_recovers_without_restarting(tmp_path, monkeypatch):
    engine, calls, states, operation = fake_controller(tmp_path, monkeypatch)
    engine.originals = copy.deepcopy(states)
    engine.baseline = BASE
    leases = {"head": True, "worker": True}
    lost = [False]
    monkeypatch.setattr(controller, "health", lambda cfg: {
        "status": "ok", "model": "m", "max_batch_size": 8, "warming": False, "live": {}})
    def remote_call(host, role, action, **extra):
        if action == "recovery_status":
            calls.append((role, action))
            return {"original_restored": True}
        if action == "abort_snapshot":
            calls.append((role, action))
            leases[role] = False
            return {"released": True}
        if action == "release":
            calls.append((role, action))
            leases[role] = False
            if role == "head" and not lost[0]:
                lost[0] = True
                raise RuntimeError("final release response lost")
            return {"released": True}
        if not leases[role]:
            raise RuntimeError("Transaction does not own remote lease")
        return operation(host, role, action, **extra)
    monkeypatch.setattr(engine, "remote", remote_call)
    with pytest.raises(RuntimeError, match="release response lost"):
        engine.restore()
    assert engine.phase == "restore_failed" and not any(leases.values())
    calls.clear()
    monkeypatch.setattr(controller, "EngineController", lambda cfg, out: engine)
    controller.recover(engine.cfg, tmp_path)
    assert engine.phase == "restored"
    assert not any(action in ("stop", "prepare", "restore", "start") for _, action in calls)
    assert {role for role, action in calls if action == "recovery_status"} == {"head", "worker"}
    assert {role for role, action in calls if action == "abort_snapshot"} == {"head", "worker"}


def test_same_token_snapshot_can_retry_after_watchdog_contention(tmp_path, monkeypatch):
    root, _ = setup_remote(tmp_path, monkeypatch)
    attempts = [0]
    def initially_busy(*args):
        attempts[0] += 1
        if attempts[0] == 1:
            raise BlockingIOError("watchdog busy")
    monkeypatch.setattr(remote.fcntl, "flock", initially_busy)
    monkeypatch.setattr(remote, "inspect", lambda name: original())
    request = {"token": "ours", "role": "head", "action": "snapshot"}
    with pytest.raises(BlockingIOError):
        remote.main(request)
    assert not (root / "lease").exists()
    assert remote.main(request)["id"] == "head-original"
    assert (root / "lease/owner").read_text() == "ours"


@pytest.mark.parametrize("mutation", [None, "id", "config", "stopped"])
def test_recovery_status_without_lease_checks_exact_saved_original(tmp_path, monkeypatch, mutation):
    root, _ = setup_remote(tmp_path, monkeypatch)
    current = original()
    monkeypatch.setattr(remote, "inspect", lambda name: copy.deepcopy(current))
    base = {"token": "ours", "role": "head"}
    remote.main({**base, "action": "snapshot"})
    remote.main({**base, "action": "abort_snapshot"})
    assert not (root / "lease").exists()
    if mutation == "id":
        current["Id"] = "replacement"
    elif mutation == "config":
        current["Config"]["Env"].append("DIFFERENT=1")
    elif mutation == "stopped":
        current["State"]["Running"] = False
    assert remote.main({**base, "action": "recovery_status"})["original_restored"] is (mutation is None)
    if mutation is not None:
        with pytest.raises(RuntimeError, match="after engine mutation"):
            remote.main({**base, "action": "abort_snapshot"})
    else:
        assert remote.main({**base, "action": "abort_snapshot"})["released"]


def test_recovery_status_refuses_foreign_lease(tmp_path, monkeypatch):
    root, _ = setup_remote(tmp_path, monkeypatch)
    (root / "lease").mkdir()
    (root / "lease/owner").write_text("foreign")
    with pytest.raises(RuntimeError, match="does not own"):
        remote.main({"token": "ours", "role": "head", "action": "recovery_status"})
    assert (root / "lease/owner").read_text() == "foreign"


@pytest.mark.parametrize("role", ["head", "worker"])
def test_round_row_budget_round_trip_and_reset(role):
    node = original(role)
    profile = {**BASE, "round_rows": 24}
    payload = remote.create_payload(node, role, profile, "trial")
    assert remote.profile_of({"Config": payload}, role) == profile
    reset = remote.create_payload({**node, "Config": payload}, role, BASE, "trial")
    assert remote.profile_of({"Config": reset}, role) == BASE


@pytest.mark.parametrize("profiler", [
    ["/opt/nvidia/nsight-compute/2025.3.1/ncu", "--csv"],
    ["/usr/local/cuda/bin/nsys", "profile", "--trace=cuda-sw"],
])
def test_profiled_head_reports_engine_stream_capacity(profiler):
    head = original()
    head["Config"]["Cmd"] = [*profiler, "tf-dsv41-lanes",
                             "--streams", "8", "--drafts", "1", "--graphs", "0", "--parallel", "4"]
    assert remote.profile_of(head, "head") == {"parallel": 8, "drafts": 1, "graphs": 0}
