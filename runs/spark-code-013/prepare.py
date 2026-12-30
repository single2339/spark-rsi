from pathlib import Path
import difflib,json
r=Path(__file__).parent
u=Path('runs/spark-code-001/upstream')
p=Path('runs/spark-code-009/parent-src')
meta=json.loads(Path('domains/spark/patches/grouped-prefill-coalesce/proposal.json').read_text())
base={f:(u/f).read_text() for f in meta['source_files']}
src={f:(p/f).read_text() for f in base}
def sub(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
f='zig/src/families/dsv41/exl3_experts.zig'
s=src[f]
s=sub(s,'    base: cuda.Module,','    codebook: u32,\n    base: cuda.Module,')
s=sub(s,'var k: Kernels = .{ .base','var k: Kernels = .{ .codebook = codebook, .base')
s=sub(s,'pub const RoutedRows =',(r/'replay.zig').read_text()+'\npub const RoutedRows =')
src[f]=sub(s,'    if (n_gu > 0) try launch(mma, s, .{ 1, i / mma_cols, n_gu * 2 }, 256, &a);','    try replayGate(k, s, mma, &a, &sc, r, d, i, n_gu, cgu);')
f='zig/src/families/dsv41/model.zig'
src[f]=sub(src[f],'                try exl3_experts.promptBatch','                exl3_experts.trace_layer = li;\n                try exl3_experts.promptBatch')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff(base[f].splitlines(True),src[f].splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in src))
