"""Transactional dual-rank engine changes, with original-container rollback."""
import base64
import json
from pathlib import Path
import signal
import select
import subprocess
import time
import uuid

from .bench import health, preflight
from .engine_remote import validate
from .evolve import write_json


class EngineController:
    def __init__(self, cfg, out):
        self.cfg, self.out = cfg, Path(out)
        self.token = uuid.uuid4().hex[:16]
        self.nodes = list(zip(cfg["hosts"], ("head", "worker")))
        if len(cfg["hosts"]) != 2:
            raise ValueError("Exactly two hosts required, ordered head then worker")
        self.acquired, self.originals, self.current = [], {}, None
        self.phase = "new"
        self.timeout = cfg.get("engine_start_timeout_s", 600)

    def remote(self, host, role, action, **extra):
        payload = base64.b64encode(json.dumps(dict(token=self.token, role=role, action=action, **extra)).encode()).decode()
        script = Path(__file__).with_name("engine_remote.py").read_text()
        p = subprocess.run(["/usr/bin/ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                            "-o", "StrictHostKeyChecking=yes", host, "python3 - " + payload],
                           input=script, capture_output=True, text=True, timeout=90)
        if p.returncode:
            raise RuntimeError(f"{host} {action} failed: {p.stderr[-1200:]}")
        observed = json.loads(p.stdout)
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out / "engine-events.jsonl").open("a") as stream:
            stream.write(json.dumps({"time": time.time(), "host": host, "role": role,
                                     "action": action, "requested_profile": extra.get("profile"),
                                     "observed": observed}) + "\n")
        return observed

    def journal(self):
        write_json(self.out / "engine-transaction.json", {"token": self.token, "phase": self.phase,
                   "nodes": self.nodes, "acquired": self.acquired, "originals": self.originals,
                   "current": self.current, "baseline": getattr(self, "baseline", None)})

    def acquire_start_lock(self):
        self.lock_process = subprocess.Popen(
            ["/usr/bin/ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
             "-o", "StrictHostKeyChecking=yes", self.cfg["hosts"][0],
             "flock -n /home/nash/deepseek-1017-data/state/start.lock "
             "sh -c 'echo READY; cat >/dev/null'"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        ready, _, _ = select.select([self.lock_process.stdout], [], [], 10)
        if not ready or self.lock_process.stdout.readline().strip() != b"READY":
            self.release_start_lock()
            raise RuntimeError("Could not acquire deployment start.lock")

    def release_start_lock(self):
        process = getattr(self, "lock_process", None)
        if process:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)

    def __enter__(self):
        preflight(self.cfg)
        self.acquire_start_lock()
        self.phase = "snapshotting"
        self.journal()
        pending = []
        try:
            for host, role in self.nodes:
                pending.append((host, role))
                self.originals[role] = self.remote(host, role, "snapshot")
                self.acquired.append((host, role))
                self.phase = "snapshotted"
                self.journal()
            self.baseline = self.originals["head"]["profile"]
            if self.baseline != self.originals["worker"]["profile"]:
                raise RuntimeError("Original rank settings disagree")
            self.current = dict(self.baseline)
            self.journal()
            self.previous_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, self.interrupt)
            return self
        except BaseException:
            self.phase = "snapshot_failed"
            self.journal()
            try:
                for host, role in reversed(pending):
                    self.remote(host, role, "abort_snapshot")
            finally:
                self.release_start_lock()
            raise

    @staticmethod
    def interrupt(signum, frame):
        raise KeyboardInterrupt("Engine experiment interrupted; restoring originals")

    def wait_ready(self, expected):
        deadline = time.monotonic() + self.timeout
        last = "not ready"
        while time.monotonic() < deadline:
            try:
                status = health(self.cfg)
                if (status.get("status") == "ok" and not status.get("warming") and
                        status.get("model") == self.cfg["model"] and status.get("max_batch_size") == expected["parallel"]):
                    for host, role in self.nodes:
                        actual = self.remote(host, role, "status")
                        if not actual["running"] or actual["profile"] != expected:
                            raise RuntimeError("Rank profile mismatch")
                        if actual["image"] != self.originals[role]["image"]:
                            raise RuntimeError("Rank image changed")
                    preflight(self.cfg)
                    return status
            except Exception as exc:
                last = str(exc)
            time.sleep(2)
        raise TimeoutError(f"Engine readiness timeout: {last}")

    def apply(self, profile):
        validate(profile)
        process = getattr(self, "lock_process", None)
        if process is not None and process.poll() is not None:
            raise RuntimeError("Deployment lock connection was lost")
        if profile == self.current and self.phase != "changing":
            return self.wait_ready(profile)
        # An unhealthy candidate may need recovery; a healthy busy service must not be stopped.
        try:
            status = health(self.cfg)
        except Exception:
            status = {}
        if status.get("live", {}).get("connections", 0) or status.get("live", {}).get("waiting", 0):
            raise RuntimeError("Refusing engine restart with active requests")
        self.phase, self.current = "changing", None
        self.journal()  # Persist recovery identity before the first mutation.
        for host, role in self.nodes:  # Stop head, then worker.
            self.remote(host, role, "stop")
        for host, role in self.nodes:
            self.remote(host, role, "prepare", profile=profile)
        for host, role in reversed(self.nodes):  # Start worker, then head.
            self.remote(host, role, "start")
        self.wait_ready(profile)
        self.current, self.phase = dict(profile), "candidate_ready"
        self.journal()
        return profile

    def restore(self):
        self.phase = "restoring"
        self.journal()
        try:
            try:
                live = health(self.cfg).get("live", {})
            except OSError:
                live = {}  # A stopped or failed candidate may already have no API.
            deadline = time.monotonic() + self.timeout
            while live.get("connections") or live.get("waiting"):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Active inference requests prevent rollback; retry engine-restore when idle")
                time.sleep(2)
                live = health(self.cfg)["live"]
            for host, role in self.nodes:
                self.remote(host, role, "stop")
            for host, role in self.nodes:
                self.remote(host, role, "restore")
            for host, role in reversed(self.nodes):
                self.remote(host, role, "start")
            self.wait_ready(self.baseline)
            for host, role in self.nodes:
                actual = self.remote(host, role, "status")
                if actual["id"] != self.originals[role]["id"] or actual["config_sha256"] != self.originals[role]["config_sha256"]:
                    raise RuntimeError("Original container/configuration not restored")
            for host, role in reversed(self.nodes):
                self.remote(host, role, "release")
            self.current, self.phase = dict(self.baseline), "restored"
        except BaseException:
            self.phase = "restore_failed"
            raise
        finally:
            self.journal()

    def __exit__(self, exc_type, exc, tb):
        # Avoid repeated Ctrl-C interrupting recovery. SIGKILL still needs engine-restore.
        old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            self.restore()
        finally:
            self.release_start_lock()
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, self.previous_sigterm)


def recover(cfg, out):
    data = json.loads((Path(out) / "engine-transaction.json").read_text())
    if data["phase"] == "restored":
        return data
    engine = EngineController(cfg, out)
    if [tuple(n) for n in data["nodes"]] != engine.nodes:
        raise ValueError("Recovery hosts differ from transaction")
    engine.token, engine.originals = data["token"], data["originals"]
    engine.baseline = data["baseline"]
    engine.acquire_start_lock()
    try:
        if data["phase"] in ("snapshotting", "snapshot_failed", "snapshotted"):
            for host, role in reversed(engine.nodes):
                engine.remote(host, role, "abort_snapshot")
            engine.phase = "restored"
            engine.journal()
        else:
            statuses = [engine.remote(host, role, "recovery_status") for host, role in engine.nodes]
            if all(s["original_restored"] for s in statuses):
                status = health(cfg)
                if (status.get("status") != "ok" or status.get("warming") or
                        status.get("model") != cfg["model"] or
                        status.get("max_batch_size") != engine.baseline["parallel"]):
                    raise RuntimeError("Original containers restored but API not ready; retry recovery")
                for host, role in reversed(engine.nodes):
                    engine.remote(host, role, "abort_snapshot")
                engine.current, engine.phase = engine.baseline, "restored"
                engine.journal()
            else:
                engine.restore()
    finally:
        engine.release_start_lock()
