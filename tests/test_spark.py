import io
import json
from unittest.mock import patch

import pytest

from spark_rsi.bench import correct, request_task, summarize, validate_policy
from spark_rsi.evolve import gate


def result(speed=1, text="1,2", cached=3, tokens=3, faults=None):
    return {"metrics": {"quality_pass_rate": 1, "slo_pass_rate": 1, "goodput_rps": speed}, "faults": faults or [],
            "rows": [{"id": "a", "text": text, "usage": {"completion_tokens": tokens,
                      "prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": cached}}}]}


def test_gate_rejects_noise_and_invalid_evidence():
    assert not gate([result(), result()], [result(1.01), result(.99)], .1)["accept"]
    assert not gate([result(), result()], [result(2), result(.8)], .1)["accept"]
    for bad in [result(2, text="bad"), result(2, cached=0), result(2, tokens=2), result(2, faults=["low memory"])]:
        assert not gate([result(), result()], [bad, bad], .1)["accept"]
    assert not gate([result()], [result(2)], .1)["accept"]
    assert gate([result(), result()], [result(1.3), result(1.3)], .1)["accept"]


@pytest.mark.parametrize("policy", [{"max_inflight": True, "order": "fifo"},
    {"max_inflight": 8, "order": "fifo"}, {"max_inflight": 2, "order": "fifo", "max_tokens": 1},
    {"max_inflight": 2, "order": "shell"}])
def test_policy_cannot_escape_space(policy):
    with pytest.raises(ValueError):
        validate_policy(policy)


def test_quality_rejects_prose_and_wrong_answers():
    task = {"check": "numbers", "expected": [1, 2, 3]}
    assert correct("1,2,3", task)
    assert not correct("Here are 1,2,3", task)
    assert not correct("1,3", task)
    assert not correct("not JSON", {"check": "json", "expected": {}})


def stream(events, done=True):
    data = "".join("data: " + json.dumps(e) + "\n\n" for e in events)
    return io.BytesIO((data + ("data: [DONE]\n\n" if done else "")).encode())


def test_stream_counts_usage_not_chunks_and_includes_local_queue():
    events = [{"choices": [{"delta": {"role": "assistant"}}]},
              {"choices": [{"delta": {"content": "SPARK_OK"}}]},
              {"choices": [{"delta": {}, "finish_reason": "stop"}]},
              {"choices": [], "usage": {"completion_tokens": 4, "prompt_tokens": 10}}]
    cfg = {"model": "m", "endpoint": "http://localhost", "timeout_s": 60}
    task = {"id": "a", "prompt": "p", "max_tokens": 16, "check": "exact", "expected": "SPARK_OK"}
    with patch("spark_rsi.bench.http_json", return_value=stream(events)) as http:
        with patch("spark_rsi.bench.time.monotonic", return_value=10):
            row = request_task(cfg, task, 8)
    assert row["ok"] and row["usage"]["completion_tokens"] == 4
    assert row["ttft_s"] == 2 and row["queue_s"] == 2
    assert http.call_args.args[1]["chat_template_kwargs"]["thinking"] is False
    for invalid in [stream(events, done=False), stream(events[:-1]),
                    stream([{"choices": [{"delta": {"reasoning_content": "thinking"}}]}])]:
        with patch("spark_rsi.bench.http_json", return_value=invalid):
            assert not request_task(cfg, task, 0)["ok"]


def test_goodput_excludes_failures_and_slo_violations():
    rows = [{"ok": True, "ttft_s": .1, "e2e_s": 1, "usage": {"completion_tokens": 4}},
            {"ok": True, "ttft_s": 10, "e2e_s": 12, "usage": {"completion_tokens": 4}},
            {"ok": False, "e2e_s": 2}]
    metrics = summarize(rows, 12, {"slo": {"ttft_s": 1, "e2e_s": 5}})
    assert metrics["goodput_rps"] == 1 / 12
    assert metrics["quality_pass_rate"] == 2 / 3


def test_memory_floor_prevents_requests():
    from spark_rsi.bench import benchmark
    cfg = {"hosts": ["node"], "min_available_gib": 3.5}
    with patch("spark_rsi.bench.health", return_value={"status": "ok", "live": {}}):
        with patch("spark_rsi.bench.available_gib", return_value=2):
            with patch("spark_rsi.bench.request_task") as request:
                with pytest.raises(RuntimeError, match="Insufficient"):
                    benchmark(cfg, [], {"max_inflight": 1, "order": "fifo"})
                request.assert_not_called()


@pytest.mark.parametrize('candidate_sha', ['other', None])
def test_engine_gate_requires_matching_token_ids_with_identical_text(candidate_sha):
    baseline, candidate = result(), result(2)
    baseline['rows'][0]['engine'] = {'token_sha': 'reference'}
    candidate['rows'][0]['engine'] = {'token_sha': candidate_sha}
    assert not gate([baseline]*2, [candidate]*2, 0, require_token_sha=True)['accept']


def test_zero_floor_accepts_small_positive_engine_mean_and_reports_variation():
    base = [result(), result()]
    pairs = [result(.98), result(1.03)]
    for run in base + pairs:
        run["rows"][0]["engine"] = {"token_sha": "same"}
    selected = gate(base, pairs, 0, require_token_sha=True, use_mean_gain=True)
    assert selected["accept"] and selected["gate_statistic"] == "paired_mean"
    assert selected["heuristic_lower_gain"] < 0 < selected["mean_gain"]
    assert not gate(base, base, 0, use_mean_gain=True)["accept"]
    pairs[0]["rows"][0]["engine"]["token_sha"] = "different"
    assert not gate(base, pairs, 0, require_token_sha=True, use_mean_gain=True)["accept"]


def test_audit_retains_wrong_answers_and_cannot_promote(monkeypatch):
    from spark_rsi import bench
    cfg = {"hosts": ["node"], "min_available_gib": 1, "slo": {"ttft_s": 2, "e2e_s": 3}}
    tasks = [{"id": "a"}, {"id": "b"}]
    policy = {"order": "fifo", "max_inflight": 1}
    monkeypatch.setattr(bench, "health", lambda cfg: {"status": "ok"})
    monkeypatch.setattr(bench, "available_gib", lambda host: 10)
    monkeypatch.setattr(bench, "request_task", lambda cfg, task, start: {
        **task, "ok": task["id"] == "b", "finish_reason": "stop", "engine": {"token_sha": "abc"},
        "usage": {"completion_tokens": 2}, "ttft_s": 1, "e2e_s": 2})
    with pytest.raises(RuntimeError, match="Warmup/quality failed"):
        bench.benchmark(cfg, tasks, policy)
    sample = bench.benchmark(cfg, tasks, policy, audit_only=True)
    assert [r["id"] for r in sample["warmup_failures"]] == ["a"]
    assert sample["metrics"]["slo_pass_rate"] == sample["metrics"]["quality_pass_rate"] == 0.5
    perfect = bench.benchmark(cfg, tasks[1:], policy, audit_only=True)
    assert not gate([result()] * 2, [perfect] * 2, 0)["accept"]
    monkeypatch.setattr(bench, "request_task", lambda *args: {"ok": False, "error": "timeout"})
    with pytest.raises(RuntimeError, match="timeout"):
        bench.benchmark(cfg, tasks, policy, audit_only=True)
