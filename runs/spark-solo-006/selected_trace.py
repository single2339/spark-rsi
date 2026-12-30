import json,subprocess,sys,tempfile,shutil
from pathlib import Path
from source import sources,patch,up
from trace_prepare import record_windows
r=Path(__file__).parent
arm=json.loads((r/'selection.json').read_text())['selected'];d=r/arm;out=r/'selected-trace'
out.mkdir(exist_ok=True)
orig,parent=sources()
for n in json.loads((d/'proposal.json').read_text())['source_files']:
    if n not in orig:orig[n]=parent[n]=(up/n).read_text()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for n,v in parent.items():
        p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(v)
    subprocess.run(['git','apply','-'],cwd=root,input=(d/'increment.patch').read_bytes(),check=True)
    src={n:(root/n).read_text() for n in parent}
assert patch(orig,src)==(d/'candidate.patch').read_bytes()
record_windows(src)
(out/'trace.patch').write_bytes(patch(orig,src))
shutil.copyfile(r/'trace/build.py',out/'build.py')
subprocess.run([sys.executable,str(out/'build.py')],check=True)
subprocess.run([sys.executable,str(r/'trace_run.py'),'selected-trace'],check=True)
subprocess.run([sys.executable,str(r/'diagnose.py'),'selected-trace'],check=True)
