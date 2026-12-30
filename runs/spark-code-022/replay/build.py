import difflib,re
from pathlib import Path
r=Path(__file__).parent
f='zig/src/families/dsv41/model.zig'
ub=(Path('runs/spark-code-001/upstream')/f).read_text()
src=(Path('runs/spark-code-009/parent-src')/f).read_text()
a=src.index('            for (states) |*state| {\n                const ch = &state.ch;\n                try prompt.gather(e, ch, ch.pm, ch.gm);')
b=src.index('            }\n',a)+len('            }\n')
src=src[:a]+(r/'gather.zig').read_text()+src[b:]
parts=re.split(r'(?=^--- a/)',Path('domains/spark/patches/grouped-prefill-coalesce/candidate.patch').read_text(),flags=re.M)
i=next(i for i,p in enumerate(parts) if p.startswith('--- a/'+f+'\n'))
parts[i]=''.join(difflib.unified_diff(ub.splitlines(True),src.splitlines(True),'a/'+f,'b/'+f))
(r/'trace.patch').write_text(''.join(parts))
builder=Path('runs/spark-code-009/build-trace.py')
exec(compile(builder.read_text(),str(builder),'exec'),{'__file__':__file__})
