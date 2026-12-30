"""Run on the head. Commit the normal launcher settings after an idle check; recover prior settings on failure."""
import fcntl,json,os,shutil,subprocess,tempfile,time,urllib.request
from pathlib import Path
home=Path.home()
release=home/'deepseek-1017-release'
config=release/'scripts/local.sh'
store=home/'.local/state/spark-rsi/deployments/solo-005'
watch=home/'deepseek-v41-tensorfold'
args=['bash',str(release/'start.sh'),'restart','--alias','deepseek-v4.1-flash','--alias','DeepSeek-V4.1-Flash-TF']
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def health():
    with opener.open('http://192.168.0.35:18891/health',timeout=10) as resp:return json.load(resp)
def idle():
    h=health();assert h['status']=='ok' and not h['warming'] and not h['live']['connections'] and not h['live']['waiting']
def restart(log):
    with (store/log).open('wb') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
def replace(data):
    fd,path=tempfile.mkstemp(dir=config.parent,prefix='.rsi-035-')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data);os.fchmod(f.fileno(),config.stat().st_mode & 0o777);f.flush();os.fsync(f.fileno())
        os.replace(path,config)
    finally:Path(path).unlink(missing_ok=True)
with (watch/'service-watch.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    assert not (watch/'optimization-maintenance').exists()
    idle()
    orig=config.read_bytes()
    prior = home/'.local/state/spark-rsi/deployments/solo-004/local.sh.solo-004'
    assert orig == prior.read_bytes()
    assert orig.count(b'IMAGE=local/tensorfold-rsi:solo-004\n') == 1
    new=orig.replace(b'IMAGE=local/tensorfold-rsi:solo-004\n',b'IMAGE=local/tensorfold-rsi:solo-005\n')
    store.mkdir(parents=True,mode=0o700,exist_ok=False)
    (store/'local.sh.before').write_bytes(orig)
    (store/'local.sh.solo-005').write_bytes(new)
    rb=store/'rollback.sh'
    rb.write_text('#!/usr/bin/env bash\nset -euo pipefail\nbase="$HOME/.local/state/spark-rsi/deployments/solo-005"\nrelease="$HOME/deepseek-1017-release"\nwatch="$HOME/deepseek-v41-tensorfold"\nexec 9>"$watch/service-watch.lock"\nflock -x 9\ntest ! -e "$watch/optimization-maintenance"\ncmp --silent "$release/scripts/local.sh" "$base/local.sh.solo-005"\npython3 - <<\'PY\'\nimport urllib.request, json\nurl=\'http://192.168.0.35:18891/health\'\ntry:\n    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url,timeout=5) as f: live=json.load(f)[\'live\']\nexcept (OSError,TimeoutError): live={}\nif live.get(\'connections\') or live.get(\'waiting\'): raise SystemExit(\'Service is busy\')\nPY\ntmp=$(mktemp "$release/scripts/.rollback-solo-005-XXXXXXXX")\ntrap \'rm -f "$tmp"\' EXIT\ncat "$base/local.sh.before" > "$tmp"\nchmod --reference="$release/scripts/local.sh" "$tmp"\nmv -fT "$tmp" "$release/scripts/local.sh"\nbash "$release/start.sh" restart --alias deepseek-v4.1-flash --alias DeepSeek-V4.1-Flash-TF 9>&-\n')
    rb.chmod(0o700)
    restart_started=False
    try:
        replace(new)
        with (store/'dry-run.log').open('w+') as f:
            subprocess.run(args,env={**os.environ,'DRY_RUN':'1'},stdout=f,stderr=subprocess.STDOUT,check=True)
            f.seek(0);dry=f.read()
            assert '--graphs 0' in dry and '--round-rows 20' in dry and 'TF_DS_GRAPHS=0' in dry and 'TF_DS_ROUND_ROWS=20' in dry and dry.count('local/tensorfold-rsi:solo-005')>=2
        idle()
        restart_started=True
        restart('start.log')
        assert health()['status']=='ok'
    except BaseException:
        replace(orig)
        if restart_started:restart('restore.log')
        raise
print('solo-005 launch and generation smoke passed',flush=True)
