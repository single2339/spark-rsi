from pathlib import Path
import difflib, subprocess,hashlib,json
r=Path(__file__).parent
source=Path('runs/spark-code-001/upstream')
parent=Path('domains/spark/patches/grouped-prefill')
p=r/'wide-service';p.mkdir(exist_ok=True)
m=json.loads((parent/'proposal.json').read_text())
d='zig/src/families/dsv41/tri_norm.zig'
tmp=r/'source';f=tmp/d;f.parent.mkdir(parents=True,exist_ok=True)
a=(source/d).read_text()
f.write_text(a)
subprocess.run(['/usr/bin/git','apply','--directory='+str(tmp.relative_to(Path.cwd())),'-'],input=(r/'proposal-r2/candidate.patch').read_bytes(),check=True)
b=f.read_text().replace('rows: usize, k: usize, n: usize) !usize {','rows: usize, k: usize, n: usize) anyerror!usize {')
assert b.count('anyerror!usize')==1
patch=(parent/'candidate.patch').read_bytes()+''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+d,tofile='b/'+d)).encode()
(p/'candidate.patch').write_bytes(patch)
m.update(target='wide-verify',hypothesis=json.loads((r/'proposal-r2/proposal.json').read_text())['hypothesis'],patch_sha256=hashlib.sha256(patch).hexdigest())
m['source_files'][d]=hashlib.sha256(a.encode()).hexdigest()
(p/'proposal.json').write_text(json.dumps(m,indent=2)+'\n')
