"""Read-only inventory. No passwords, environment dumps, or remote changes."""
import concurrent.futures
import json
import subprocess


def ssh(host, command):
    result = subprocess.run(
        ["/usr/bin/ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
         "-o", "StrictHostKeyChecking=yes", host, command],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode:
        raise RuntimeError(f"{host}: {result.stderr.strip()}")
    return result.stdout


INVENTORY = r'''python3 - <<'PY'
import json, pathlib, subprocess
def cmd(argv):
    p = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    return {"returncode":p.returncode,"stdout":p.stdout,"stderr":p.stderr}
out={}
for key,argv in {
 "hostname":["hostname"],"os":["cat","/etc/os-release"],
 "architecture":["uname","-m"],"memory":["cat","/proc/meminfo"],
 "gpu":["nvidia-smi"],"addresses":["ip","-j","address"],
 "routes":["ip","-j","route"],"rdma":["rdma","link","show"],
 "rdma_devices":["ibv_devinfo"],"disk":["df","-h","/"],
 "containers":["docker","ps","--format","{{.Names}}\t{{.Image}}\t{{.Ports}}"],
}.items():
    try: out[key]=cmd(argv)
    except (OSError,subprocess.TimeoutExpired) as e: out[key]={"error":str(e)}
out["interfaces"]={}
for name in ["enP7s7","enp1s0f0np0","enP2p1s0f0np0"]:
    out["interfaces"][name]={}
    for field in ["speed","mtu","operstate"]:
        try: out["interfaces"][name][field]=(pathlib.Path('/sys/class/net')/name/field).read_text().strip()
        except OSError: pass
p=cmd(["docker","inspect","dsv41-1017-exl3-tf"])
if p["returncode"]==0:
    d=json.loads(p["stdout"])[0]
    out["engine"]={"image_id":d["Image"],"command":d["Args"],"mounts":d["Mounts"],"started_at":d["State"]["StartedAt"]}
print(json.dumps(out))
PY'''


def inventory(hosts):
    def one(host):
        try:
            return host, json.loads(ssh(host, INVENTORY))
        except Exception as exc:
            return host, {"error": str(exc)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        return dict(pool.map(one, hosts))


def available_gib(host):
    raw = ssh(host, "cat /proc/meminfo")
    return int(next(line.split()[1] for line in raw.splitlines()
                    if line.startswith("MemAvailable:"))) / 1024**2
