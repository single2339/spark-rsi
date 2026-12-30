from pathlib import Path
import difflib,re,subprocess,tempfile
r=Path(__file__).parent
p='zig/src/families/dsv41/exl3_experts.zig'
parts=re.split(r'(?=^--- a/)',Path('domains/spark/patches/grouped-prefill-coalesce/candidate.patch').read_text(),flags=re.M)
i=next(i for i,s in enumerate(parts) if s.startswith('--- a/'+p+'\n'))
base=(Path('runs/spark-code-001/upstream')/p).read_text()
with tempfile.TemporaryDirectory() as tmp:
    dst=Path(tmp)/p
    dst.parent.mkdir(parents=True)
    dst.write_text(base)
    subprocess.run(['git','apply','-'],input=parts[i],text=True,cwd=tmp,check=True)
    src=dst.read_text()
anchor='    try launch(k.gateup_epilogue, s, .{ p, i / 128, 1 }, 32, &a);'
assert src.count(anchor)==1
src=src.replace(anchor,anchor+'\n    try observeExactZeros(s, ex, sc, pick, r);')
src=src+'\n'+(r/'certificate.zig').read_text()
parts[i]=''.join(difflib.unified_diff(base.splitlines(True),src.splitlines(True),'a/'+p,'b/'+p))
(r/'trace.patch').write_text(''.join(parts))
builder=Path('runs/spark-code-009/build-trace.py')
exec(compile(builder.read_text(),str(builder),'exec'),{'__file__':__file__})
