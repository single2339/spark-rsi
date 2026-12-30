import json,shutil,subprocess,sys,tempfile
from pathlib import Path
from analysis import analyze
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
def replay(arm,split,reference):
    out=r/arm/('replay-'+split);out.mkdir(exist_ok=True)
    if (out/'metrics.json').exists():return read(out/'metrics.json')
    if (out/'health-after.json').exists() and (out/'head.log').exists():return analyze(out)
    if arm=='solo-006':
        b=read('runs/spark-solo-006/selected-trace/trace-build.json')
    else:
        cfg=read('domains/spark/engine-config.json');h,w=cfg['hosts']
        digest=read(r/arm/'build/builds.json')['candidate']['worker']
        assert len(digest)==64 and all(c in 'abcdef0123456789' for c in digest)
        dest=f'.local/state/spark-rsi/builds/{digest}'
        with tempfile.TemporaryFile() as binary:
            subprocess.run(['ssh',w,f'cat {dest}/tf-dsv41-lanes'],stdout=binary,check=True)
            binary.seek(0)
            command=f'set -eu; mkdir -p {dest}; tmp=$(mktemp {dest}/.lane.XXXXXXXX); trap \'rm -f "$tmp"\' EXIT; cat > "$tmp"; test "$(sha256sum < "$tmp" | cut -d" " -f1)" = {digest}; chmod 0555 "$tmp"; mv "$tmp" {dest}/tf-dsv41-lanes'
            subprocess.run(['ssh',h,command],stdin=binary,check=True)
        b=dict(sha256=digest)
    write_json(out/'trace-build.json',b)
    subprocess.run([sys.executable,str(r/'trace_run.py'),str(out.relative_to(r)),split,str(reference)],check=True)
    return analyze(out)
