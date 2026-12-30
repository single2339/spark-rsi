"""Switch the EOS candidate inside one 023 lane process and count actual per-round selected weights."""
from pathlib import Path
import json,difflib,tempfile,subprocess
r=Path(__file__).parent;u=Path('runs/spark-code-001/upstream')
read=lambda p:json.loads(Path(p).read_text())
run=r.parent;files=list(read(run/'service/proposal.json')['source_files']);fam='zig/src/families/dsv41/'
z=fam+'round.zig';f=fam+'lanes.zig';m=fam+'lanes_main.zig'
files.append(z)
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 for n in files:
    p=root/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((u/n).read_bytes())
 for patch,args in [(run/'service/candidate.patch',[]),(Path('runs/spark-code-006/trace.patch'),['--include='+z])]:
    subprocess.run(['git','apply',*args,'-'],cwd=root,check=True,input=patch.read_bytes())
 src={n:(root/n).read_text() for n in files}
def once(n,a,b):
 assert src[n].count(a)==1,a
 src[n]=src[n].replace(a,b)
once(f,'    fn stopBoundedDraft(','''    var traffic_group:usize=0;
    fn stopBoundedDraft(''')
mark='fn stopBoundedDraft(ptr: *anyopaque, s: *lanes.Stream, requested: u32) u32 {'
once(f,mark,mark+'\n        if(traffic_group%2!=0) return requested;')
mark='        if (streams.len < 2 or streams.len > max_streams or m.world != 2 or m.eng.two != null) return;'
once(f,mark,mark+'\n        traffic_group+=1;')
mark='        while (admitted < reqs.len and core.activeCount() + admitted - first < par) {'
once(m,mark,'        while (first==finished and admitted < reqs.len and admitted-first < 4 and core.activeCount()+admitted-first < par) {')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((u/n).read_text().splitlines(True),src[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in files))
