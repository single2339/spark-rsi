from pathlib import Path
import difflib,re,subprocess,tempfile
r=Path(__file__).parent
p='zig/src/families/dsv41/lanes.zig'
parts=re.split(r'(?=^--- a/)',(r.parent/'trace.patch').read_text(),flags=re.M)
i=next(i for i,s in enumerate(parts) if s.startswith('--- a/'+p+'\n'))
base=(Path('runs/spark-code-001/upstream')/p).read_text()
with tempfile.TemporaryDirectory() as tmp:
    dst=Path(tmp)/p
    dst.parent.mkdir(parents=True)
    dst.write_text(base)
    subprocess.run(['git','apply','-'],input=parts[i],text=True,cwd=tmp,check=True)
    src=dst.read_text()
anchor='            b.wins[i] = .{ .row = b.r,'
assert src.count(anchor)==1
src=src.replace(anchor,(r/'window.zig').read_text()+anchor)
parts[i]=''.join(difflib.unified_diff(base.splitlines(True),src.splitlines(True),'a/'+p,'b/'+p))
(r/'trace.patch').write_text(''.join(parts))
b=Path('runs/spark-code-009/build-trace.py')
exec(compile(b.read_text(),str(b),'exec'),{'__file__':__file__})
