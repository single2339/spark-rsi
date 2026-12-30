"""Create one local production image per rank from its running base and the promoted binary."""
import json,shlex,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
m=json.loads(Path('/Users/nanxin/RSI/runs/spark-solo-004/EXPERT_FIRST/build/builds.json').read_text())
cfg=json.loads(Path('domains/spark/engine-config.json').read_text())
def make(it):
    host,role=it
    dig=m['candidate'][role]
    exe='tensorfold-native' if role=='head' else 'tf-dsv41-lanes'
    dest=('/opt/tensorfold/native/bin/' if role=='head' else '/opt/tensorfold/bin/')+exe
    tag='local/tensorfold-rsi:solo-004'
    cmd=f'''set -eu
umask 077
base=$(docker inspect --format '{{{{.Config.Image}}}}' dsv41-1017-exl3-tf)
id=$(docker inspect --format '{{{{.Image}}}}' dsv41-1017-exl3-tf)
test "$(docker image inspect --format '{{{{.Id}}}}' "$base")" = "$id"
test "$(docker exec dsv41-1017-exl3-tf sha256sum /proc/1/exe | cut -d' ' -f1)" = {m['original'][role]}
source="$HOME/.local/state/spark-rsi/builds/{dig}/{exe}"
test "$(sha256sum "$source" | cut -d' ' -f1)" = {dig}
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
cp "$source" "$ctx/{exe}"
chmod 0555 "$ctx/{exe}"
printf 'FROM %s\\nCOPY {exe} {dest}\\n' "$base" > "$ctx/Dockerfile"
docker build --pull=false --network none -t {tag} "$ctx" >&2
test "$(docker run --rm --network none --entrypoint /usr/bin/sha256sum {tag} {dest} | cut -d' ' -f1)" = {dig}
docker image inspect --format '{{{{.Id}}}}' {tag}
'''
    res=subprocess.run(['ssh','-o','BatchMode=yes',host,'bash -s'],input=cmd,text=True,capture_output=True)
    (r/(role+'-image.log')).write_text(res.stderr)
    res.check_returncode()
    return role,dict(host=host,tag=tag,image=res.stdout.strip().splitlines()[-1],binary=dig,path=dest)
with ThreadPoolExecutor(2) as pool:images=dict(pool.map(make,zip(cfg['hosts'],('head','worker'),strict=True)))
write_json(r/'images.json',images)
