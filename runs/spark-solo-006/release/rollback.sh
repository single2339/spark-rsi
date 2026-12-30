#!/usr/bin/env bash
set -euo pipefail
base="$HOME/.local/state/spark-rsi/deployments/solo-006"
release="$HOME/deepseek-1017-release"
watch="$HOME/deepseek-v41-tensorfold"
exec 9>"$watch/service-watch.lock"
flock -x 9
test ! -e "$watch/optimization-maintenance"
cmp --silent "$release/scripts/local.sh" "$base/local.sh.solo-006"
python3 - <<'PY'
import urllib.request, json
url='http://192.168.0.35:18891/health'
try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=5) as f: live=json.load(f)['live']
except (OSError,TimeoutError): live={}
if live.get('connections') or live.get('waiting'): raise SystemExit('Service is busy')
PY
tmp=$(mktemp "$release/scripts/.rollback-solo-006-XXXXXXXX")
trap 'rm -f "$tmp"' EXIT
cat "$base/local.sh.before" > "$tmp"
chmod --reference="$release/scripts/local.sh" "$tmp"
mv -fT "$tmp" "$release/scripts/local.sh"
bash "$release/start.sh" restart --alias deepseek-v4.1-flash --alias DeepSeek-V4.1-Flash-TF 9>&-
