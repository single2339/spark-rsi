from pathlib import Path
import difflib,re,subprocess,tempfile
r=Path(__file__).parent
p='zig/src/families/dsv41/draft.zig'
raw=Path('runs/spark-code-014/service/candidate.patch').read_text()
parts=re.split(r'(?=^--- a/)',raw,flags=re.M)
i=next(i for i,s in enumerate(parts) if s.startswith('--- a/'+p+'\n'))
base=(Path('runs/spark-code-001/upstream')/p).read_text()
with tempfile.TemporaryDirectory() as tmp:
    dst=Path(tmp)/p
    dst.parent.mkdir(parents=True)
    dst.write_text(base)
    subprocess.run(['git','apply','--unsafe-paths','-'],input=parts[i],text=True,cwd=tmp,check=True)
    src=dst.read_text()
anchor='        dr.streams = N;'
assert src.count(anchor)==1
src=src.replace(anchor,(r/'branch.zig').read_text()+anchor)
parts[i]=''.join(difflib.unified_diff(base.splitlines(True),src.splitlines(True),'a/'+p,'b/'+p))
(r/'trace.patch').write_text(''.join(parts))
builder=Path('runs/spark-code-009/build-trace.py')
exec(compile(builder.read_text(),str(builder),'exec'),{'__file__':__file__})
