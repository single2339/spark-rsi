"""Executed over SSH on a Spark. Private snapshots never leave that host."""
import base64
import copy
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import sys
import urllib.parse

NAME = "dsv41-1017-exl3-tf"
ROOT = Path.home() / ".local/state/spark-rsi"
WATCH = Path.home() / "deepseek-v41-tensorfold"


class Docker(http.client.HTTPConnection):
    def __init__(self):
        super().__init__("localhost", timeout=45)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect("/var/run/docker.sock")


def api(method, path, body=None, missing=False):
    connection = Docker()
    connection.request(method, "/v1.47" + path,
                       body=None if body is None else json.dumps(body),
                       headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    if missing and response.status == 404:
        return None
    if response.status >= 400:
        raise RuntimeError(f"Docker {method} {path}: HTTP {response.status}: {data.decode()[:500]}")
    return json.loads(data) if data else None


def inspect(name):
    return api("GET", f"/containers/{name}/json", missing=True)


def flag(args, name, value=None):
    index = args.index(name)
    if value is None:
        return args[index + 1]
    args[index + 1] = str(value)


SPACE = {"parallel": (4, 8), "drafts": (0, 1), "graphs": (0, 1), "fix_k": (2, 4), "round_rows": (16, 20, 24)}


def profile_of(container, role):
    args = container["Config"]["Cmd"]
    if args[0] in ("/opt/nvidia/nsight-compute/2025.3.1/ncu", "/usr/local/cuda/bin/nsys"):
        args = args[args.index("tf-dsv41-lanes"):]
    env = dict(x.split("=", 1) for x in container["Config"].get("Env", []))
    if role == "head" and args[0] != "tf-dsv41-lanes":
        profile = {"parallel": int(flag(args, "--parallel")), "drafts": int("--no-drafts" not in args),
                   "graphs": int(env["TF_DS_GRAPHS"])}
        depth = env.get("TF_DS_FIX_K")
        round_rows = env.get("TF_DS_ROUND_ROWS")
    else:
        profile = {"parallel": int(flag(args, "--streams")), "drafts": int(flag(args, "--drafts")),
                   "graphs": int(flag(args, "--graphs"))}
        depth = flag(args, "--fix-k") if "--fix-k" in args else None
        round_rows = flag(args, "--round-rows") if "--round-rows" in args else None
    if round_rows is not None:
        profile["round_rows"] = int(round_rows)
    if depth is not None:
        profile["fix_k"] = int(depth)
    return profile


def validate(profile):
    if not {"parallel", "drafts", "graphs"} <= profile.keys() <= SPACE.keys() or any(
            type(value) is not int or value not in SPACE[key] for key, value in profile.items()):
        raise ValueError("Invalid engine profile")


def create_payload(original, role, profile, token):
    validate(profile)
    payload = copy.deepcopy(original["Config"])
    payload["Image"] = original["Image"]  # Immutable ID, not the shared mutable tag.
    args = payload["Cmd"]
    if role == "head":
        flag(args, "--parallel", profile["parallel"])
        args[:] = [x for x in args if x != "--no-drafts"]
        if not profile["drafts"]:
            args.append("--no-drafts")
        env = dict(x.split("=", 1) for x in payload["Env"])
        for key, name in (("fix_k", "TF_DS_FIX_K"), ("round_rows", "TF_DS_ROUND_ROWS")):
            if key in profile:
                env[name] = str(profile[key])
            else:
                env.pop(name, None)
        env.update(TF_DS_STREAMS=str(profile["parallel"]), TF_DS_GRAPHS=str(profile["graphs"]))
        payload["Env"] = [f"{k}={v}" for k, v in env.items()]
    else:
        env = dict(x.split("=", 1) for x in payload["Env"])
        if "TF_DS_STREAMS" in env:
            env["TF_DS_STREAMS"] = str(profile["parallel"])
        payload["Env"] = [f"{k}={v}" for k, v in env.items()]
        for key, name in (("fix_k", "--fix-k"), ("round_rows", "--round-rows")):
            if name in args:
                index = args.index(name)
                del args[index:index + 2]
            if key in profile:
                args.extend([name, str(profile[key])])
        for key, arg in [("parallel", "--streams"), ("drafts", "--drafts"), ("graphs", "--graphs")]:
            flag(args, arg, profile[key])
    payload["Labels"] = {**(payload.get("Labels") or {}), "spark-rsi.owner": token}
    payload["HostConfig"] = copy.deepcopy(original["HostConfig"])
    return payload


def summary(container, role):
    return {"id": container["Id"], "image": container["Image"], "name": container["Name"],
            "running": container["State"]["Running"], "profile": profile_of(container, role),
            "config_sha256": hashlib.sha256(json.dumps(
                [container["Config"], container["HostConfig"]], sort_keys=True).encode()).hexdigest()}


def save(path, value):
    path.write_text(json.dumps(value))
    path.chmod(0o600)


def main(request):
    token, role, action = request["token"], request["role"], request["action"]
    if not token.isalnum() or role not in ("head", "worker"):
        raise ValueError("Invalid transaction identity")
    if action == "prepare":
        validate(request["profile"])
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    state = ROOT / token
    lease = ROOT / "lease"
    if action == "snapshot":
        if lease.exists() and (lease / "owner").read_text() == token and (state / "original.json").exists():
            return summary(json.loads((state / "original.json").read_text()), role)
        lease.mkdir(mode=0o700)  # Refuse to steal an existing transaction.
        (lease / "owner").write_text(token)
        try:
            state.mkdir(mode=0o700, exist_ok=True)
            # Wait for an already-running service watchdog before setting its existing opt-out.
            if role == "head":
                with (WATCH / "service-watch.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    marker = WATCH / "optimization-maintenance"
                    save(state / "maintenance.json", {"owned": not marker.exists()})
                    if not marker.exists():
                        marker.write_text(token)
            original = inspect(NAME)
            if not original or not original["State"]["Running"]:
                raise RuntimeError("Original container is not running")
            if original["HostConfig"]["AutoRemove"] or original["HostConfig"]["NetworkMode"] != "host":
                raise RuntimeError("Only retained, host-network containers are supported")
            validate(profile_of(original, role))
            save(state / "original.json", original)
            return summary(original, role)
        except BaseException:
            release(state, lease, token, role)
            raise
    if action in ("recovery_status", "abort_snapshot"):
        if lease.exists() and (lease / "owner").read_text() != token:
            raise RuntimeError("Transaction does not own remote lease")
        restored = False
        if (state / "original.json").exists():
            saved = json.loads((state / "original.json").read_text())
            actual = inspect(NAME)
            restored = bool(actual and actual["Id"] == saved["Id"] and actual["State"]["Running"]
                            and summary(actual, role)["config_sha256"] == summary(saved, role)["config_sha256"])
        if action == "recovery_status":
            return {"original_restored": restored}
        if (state / "original.json").exists() and not restored:
            raise RuntimeError("Cannot abort snapshot after engine mutation")
        release(state, lease, token, role)
        return {"released": True}
    if not lease.exists() or (lease / "owner").read_text() != token:
        raise RuntimeError("Transaction does not own remote lease")
    original = json.loads((state / "original.json").read_text())
    current = inspect(NAME)
    if current and current["Id"] != original["Id"] and current["Config"].get("Labels", {}).get("spark-rsi.owner") != token:
        raise RuntimeError("Foreign container owns production name; refusing destructive operation")
    if action == "stop":
        if current and current["State"]["Running"]:
            api("POST", f"/containers/{current['Id']}/stop?t=15")
        return {"stopped": True}
    if action in ("prepare", "restore"):
        if current and current["State"]["Running"]:
            raise RuntimeError("Stop both ranks before changing either")
        if current and current["Id"] != original["Id"]:
            api("DELETE", f"/containers/{current['Id']}")
        if action == "restore":
            saved = inspect(original["Id"])
            if saved["Name"] != "/" + NAME:
                api("POST", f"/containers/{original['Id']}/rename?name={NAME}")
            return summary(inspect(original["Id"]), role)
        if inspect(original["Id"])["Name"] == "/" + NAME:
            api("POST", f"/containers/{original['Id']}/rename?name={NAME}-rsi-{token}")
        payload = create_payload(original, role, request["profile"], token)
        if request.get("phase_profile"):
            env = dict(item.split("=", 1) for item in payload["Env"])
            args = payload["Cmd"]
            if role == "head":
                requests_file = state / "requests.json"
                save(requests_file, {"requests": request["requests"]})
                payload["HostConfig"]["Binds"] = list(payload["HostConfig"].get("Binds") or [])
                payload["HostConfig"]["Binds"].append(f"{requests_file}:/rsi-requests.json:ro")
                args = ["tf-dsv41-lanes", args[2], env["TF_DS_RANK_CACHE"], "0", env["TF_TP_WORLD"],
                        env["TF_TP_MASTER"], env["TF_TP_PORT"], env["TF_DS_KIT"],
                        "--engram", env["TF_DS_ENGRAM"], "--token-map", env["TF_DS_TOKEN_MAP"],
                        "--rdma", env["TF_RDMA_DEVICES"], "--pool", flag(args, "--context"),
                        "--streams", env["TF_DS_STREAMS"], "--graphs", env["TF_DS_GRAPHS"],
                        "--side", env["TF_DS_HC_SIDE"], "--aio", env["TF_DS_ENGRAM_AIO"],
                        "--prefetch", env["TF_DS_L2_PREFETCH"], "--drafts", str(request["profile"]["drafts"]),
                        "--requests", "/rsi-requests.json", "--parallel", str(request["inflight"])]
                for key, name in (("fix_k", "--fix-k"), ("round_rows", "--round-rows")):
                    if key in request["profile"]:
                        args.extend([name, str(request["profile"][key])])
            profile_level = 0 if request.get("native_timing") else 2
            if request.get("round_wall_only"):
                profile_level = 1
            payload["Cmd"] = args + ["--profile", str(profile_level)]
            if request.get("nsight_compute"):
                profiler = "/opt/nvidia/nsight-compute/2025.3.1"
                host_config = payload["HostConfig"]
                host_config["Binds"] = list(host_config.get("Binds") or []) + [f"{profiler}:{profiler}:ro"]
                host_config["CapAdd"] = sorted(set(host_config.get("CapAdd") or []) | {"SYS_ADMIN"})
                payload["Cmd"] = [profiler + "/ncu", "--profile-from-start", "off",
                                  "--clock-control", "none", "--cache-control", "none",
                                  "--kernel-name", "regex:.*grouped_cp_kernel.*",
                                  "--metrics", "lts__d_sectors_fill_sysmem.sum",
                                  "--csv", "--page", "raw", "--print-units", "base"] + payload["Cmd"]
            elif request.get("cuda_timeline"):
                reports = state / "timeline"
                reports.mkdir(mode=0o700, exist_ok=True)
                host_config = payload["HostConfig"]
                host_config["Binds"] = list(host_config.get("Binds") or []) + [f"{reports}:/rsi-timeline:rw"]
                payload["Cmd"] = ["/usr/local/cuda/bin/nsys", "profile", "--trace=cuda-sw",
                                  "--sample=none", "--cpuctxsw=none", "--export=sqlite",
                                  "-o", "/rsi-timeline/kernels"] + payload["Cmd"]
            env["TF_DS_CLOCK_MARKS"] = "1" if profile_level == 2 else "0"
            payload["Env"] = [f"{k}={v}" for k, v in env.items()]
            payload["HostConfig"]["RestartPolicy"] = {"Name": "no"}
        binary = request.get("binary")
        if binary:
            if len(binary) != 64 or any(c not in "0123456789abcdef" for c in binary):
                raise ValueError("Expected SHA256 of an engine binary")
            native_server = role == "head" and not request.get("phase_profile")
            name = "tensorfold-native" if native_server else "tf-dsv41-lanes"
            artifact = ROOT / "builds" / binary / name
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != binary:
                raise ValueError("Engine binary digest mismatch")
            prefix = "/opt/tensorfold/native/bin" if native_server else "/opt/tensorfold/bin"
            payload["HostConfig"]["Binds"] = list(payload["HostConfig"].get("Binds") or [])
            payload["HostConfig"]["Binds"].append(f"{artifact}:{prefix}/{name}:ro")
        created = api("POST", f"/containers/create?name={NAME}", payload)
        return summary(inspect(created["Id"]), role)
    if action == "start":
        if not current["State"]["Running"]:
            api("POST", f"/containers/{current['Id']}/start")
        return summary(inspect(NAME), role)
    if action == "status":
        return summary(current, role)
    if action == "release":
        if not current or current["Id"] != original["Id"] or not current["State"]["Running"]:
            raise RuntimeError("Cannot release lease before original is running")
        release(state, lease, token, role)
        return {"released": True}
    raise ValueError("Unknown remote action")


def release(state, lease, token, role):
    record = state / "maintenance.json"
    marker = WATCH / "optimization-maintenance"
    if role == "head" and record.exists() and json.loads(record.read_text())["owned"]:
        if marker.exists() and marker.read_text() == token:
            marker.unlink()
    if lease.exists() and (lease / "owner").read_text() == token:
        (lease / "owner").unlink()
        lease.rmdir()


if __name__ == "__main__":
    print(json.dumps(main(json.loads(base64.b64decode(sys.argv[1])))))
