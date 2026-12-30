import json

import pytest

from spark_rsi.draft_audit import audit_windows, window_gain


def test_ordinary_correction_already_commits_eos():
    assert window_gain([11, 15], [[11, 1]], [11, 1]) == (2, 0, 0)


def test_cost_bounds_use_dispatched_width_and_preserve_primary():
    assert window_gain([7, 10], [[7, 8, 9, 1]], [7, 8, 9, 1]) == (2, 1, 1)
    assert window_gain([7, 8], [[9, 10]], [7, 8, 9]) == (3, 0, 0)


def test_observed_history_override_and_peer_mismatch(tmp_path):
    run, ref = tmp_path / "run", tmp_path / "ref"
    protocol = dict(model="target", inflight=1, requests=[dict(name="s", prompt=[20])])
    for folder in (run, ref):
        folder.mkdir()
        (folder / "protocol.json").write_text(json.dumps(protocol))
    reply = dict(name="s", reply=[4, 5, 1], reason="stop")
    (ref / "profile.json").write_text(json.dumps({"head": [reply]}))
    rows = [dict(branch_slot=0, q0=1, anchor=4, fork=0, native=[42], alternate=[5]),
            dict(verified_slot=0, q0=1, ids=[4, 8]),
            dict(verified_slot=0, q0=2, ids=[5])]
    ranks = {"head": rows + [reply], "worker": rows.copy()}
    (run / "profile.json").write_text(json.dumps(ranks))
    result = audit_windows(run, ref)
    assert (result["post_prefill_committed"], result["rank2_extra_upper_at_observed_width"]) == (2, 1)
    ranks["worker"][-1] = dict(verified_slot=0, q0=2, ids=[9])
    (run / "profile.json").write_text(json.dumps(ranks))
    with pytest.raises(ValueError, match="traces disagree"):
        audit_windows(run, ref)
