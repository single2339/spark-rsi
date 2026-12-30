"""Fixed workload evaluator; candidates cannot modify requests or grading."""
import concurrent.futures
import json
import math
import re
import threading
import time
import urllib.request

from .remote import available_gib


def http_json(url, body=None, timeout=60):
    # LAN traffic must not use a workstation's HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    return opener.open(request, timeout=timeout)


def health(cfg):
    with http_json(cfg["endpoint"] + "/health", timeout=5) as response:
        return json.load(response)


def validate_policy(policy):
    if set(policy) != {"max_inflight", "order"}:
        raise ValueError("Only max_inflight and order may evolve")
    if type(policy["max_inflight"]) is not int or policy["max_inflight"] not in (1, 2, 4):
        raise ValueError("max_inflight must be 1, 2 or 4")
    if policy["order"] not in ("fifo", "shortest_first"):
        raise ValueError("Unsupported ordering")
    return policy


def correct(text, task):
    try:
        if task["check"] == "json":
            return json.loads(text) == task["expected"]
        if task["check"] == "numbers":
            # Reject prose and additional numbers, including a copied task ID.
            return (re.fullmatch(r"[\d\s,\[\]]+", text) is not None and
                    [int(x) for x in re.findall(r"\d+", text)] == task["expected"])
        return text.strip() == task["expected"]
    except (ValueError, TypeError):
        return False


def request_task(cfg, task, admitted_at):
    dispatched = time.monotonic()
    body = {"model": cfg["model"], "messages": [{"role": "user", "content": task["prompt"]}],
            "max_tokens": task["max_tokens"], "temperature": 0, "top_p": 1,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False}}
    first = last = None
    text, usage, engine, speculative, reason, done = "", {}, {}, {}, None, False
    try:
        with http_json(cfg["endpoint"] + "/v1/chat/completions", body, cfg["timeout_s"]) as response:
            for line in response:
                if time.monotonic() - dispatched > cfg["timeout_s"]:
                    raise TimeoutError("Request wall-time budget exceeded")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                usage = event.get("usage") or usage
                engine = event.get("tensorfold") or engine
                speculative = event.get("speculative") or speculative
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    if delta.get("reasoning_content"):
                        raise ValueError("Thinking unexpectedly enabled")
                    content = delta.get("content") or ""
                    if content:
                        now = time.monotonic()
                        first = now if first is None else first
                        last = now
                        text += content
                    reason = choice.get("finish_reason") or reason
        tokens = usage.get("completion_tokens")
        if not done or first is None or type(tokens) is not int or tokens < 1:
            raise ValueError("Incomplete stream or missing token usage")
        end = time.monotonic()
        return {"id": task["id"], "ok": reason == "stop" and correct(text, task),
                "text": text, "finish_reason": reason, "usage": usage, "engine": engine, "speculative": speculative,
                "queue_s": dispatched - admitted_at, "ttft_s": first - admitted_at,
                "e2e_s": end - admitted_at, "request_s": end - dispatched,
                "tpot_s": (last - first) / (tokens - 1) if tokens > 1 else None}
    except Exception as exc:
        return {"id": task["id"], "ok": False, "error": str(exc), "text": text,
                "e2e_s": time.monotonic() - admitted_at}


def percentile(values, q):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * q) - 1)] if values else None


def summarize(rows, elapsed, cfg):
    successful = [r for r in rows if r["ok"]]
    good = [r for r in successful if r["ttft_s"] <= cfg["slo"]["ttft_s"]
            and r["e2e_s"] <= cfg["slo"]["e2e_s"]]
    return {"requests": len(rows), "quality_pass_rate": len(successful) / len(rows),
            "goodput_rps": len(good) / elapsed, "slo_pass_rate": len(good) / len(rows), "elapsed_s": elapsed,
            "output_tps": sum(r.get("usage", {}).get("completion_tokens", 0) for r in rows) / elapsed,
            "p95_ttft_s": percentile([r["ttft_s"] for r in rows if "ttft_s" in r], .95),
            "p95_e2e_s": percentile([r["e2e_s"] for r in rows], .95)}


def preflight(cfg):
    status = health(cfg)
    if status.get("status") != "ok" or status.get("warming"):
        raise RuntimeError("Engine is not ready")
    if status.get("live", {}).get("connections", 0) or status.get("live", {}).get("waiting", 0):
        raise RuntimeError("Engine is serving other requests; retry when idle")
    memories = {host: available_gib(host) for host in cfg["hosts"]}
    if min(memories.values()) < cfg["min_available_gib"]:
        raise RuntimeError(f"Insufficient available memory: {memories}")
    return {"health": status, "available_gib": memories}


def benchmark(cfg, tasks, policy, *, audit_only=False):
    validate_policy(policy)
    before = preflight(cfg)
    # Identical warm-cache protocol for every arm, outside timed measurements.
    warmup_failures = []
    for task in tasks:
        result = request_task(cfg, task, time.monotonic())
        if not result["ok"]:
            if (not audit_only or "error" in result or result.get("finish_reason") != "stop"
                    or not result.get("engine", {}).get("token_sha")):
                raise RuntimeError(f"Warmup/quality failed: {result}")
            warmup_failures.append(result)
    ordered = sorted(tasks, key=lambda t: len(t["prompt"])) if policy["order"] == "shortest_first" else tasks
    stop = threading.Event()
    faults, samples = [], []

    def monitor():
        while not stop.is_set():
            try:
                sample = {host: available_gib(host) for host in cfg["hosts"]}
                samples.append(sample)
                if min(sample.values()) < cfg["min_available_gib"]:
                    faults.append("Memory floor crossed")
                    return
            except Exception as exc:
                faults.append(f"Monitor failed: {exc}")
                return
            stop.wait(1)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    start = time.monotonic()

    def execute(task):
        if faults:
            return {"id": task["id"], "ok": False, "error": "Admission stopped", "e2e_s": time.monotonic() - start}
        return request_task(cfg, task, start)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=policy["max_inflight"]) as pool:
            rows = list(pool.map(execute, ordered))
        elapsed = time.monotonic() - start
    finally:
        stop.set()
        watcher.join(timeout=65)
    after = health(cfg)
    if after.get("warming") or after.get("status") != "ok":
        faults.append("Engine unhealthy after run")
    if audit_only and any("error" in row or row.get("finish_reason") != "stop"
                          or not row.get("engine", {}).get("token_sha") for row in rows):
        faults.append("Incomplete or unverified timed audit response")
    audit = {"audit_only": True, "warmup_failures": warmup_failures} if audit_only else {}
    return {**audit, "policy": policy, "before": before, "after": after, "memory_samples": samples,
            "faults": faults, "metrics": summarize(rows, elapsed, cfg), "rows": rows,
            "protocol": "closed finite batch, common arrival time, warm cache, natural EOS"}
