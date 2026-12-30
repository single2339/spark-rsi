from pathlib import Path
import tempfile,subprocess,difflib,json
r=Path(__file__).parent
base=Path('domains/spark/patches/grouped-greedy-prompt-head')
up=Path('runs/spark-code-001/upstream')
names=json.loads((base/'proposal.json').read_text())['source_files']
with tempfile.TemporaryDirectory() as temp:
    tree=Path(temp)
    for n in names:
        path=tree/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],cwd=tree,input=(base/'candidate.patch').read_bytes(),check=True)
    f=tree/'zig/src/families/dsv41'
    def replace(text,old,new):
        assert text.count(old)==1,old
        return text.replace(old,new)
    p=f/'exl3_experts.zig';s=p.read_text()
    s=replace(s,'    base: cuda.Module,','    codebook: u32,\n    base: cuda.Module,')
    s=replace(s,'var k: Kernels = .{ .base','var k: Kernels = .{ .codebook=codebook,.base')
    s=replace(s,'pub const RoutedRows =',(r/'replay.zig').read_text()+'\npub const RoutedRows =')
    s=replace(s,'    if (n_gu > 0) try launch(mma, s, .{ 1, i / mma_cols, n_gu * 2 }, 256, &a);','    try replayGate(k,s,mma,&a,&sc,r,d,i,n_gu,cgu,ex);')
    p.write_text(s)
    p=f/'model.zig';p.write_text(replace(p.read_text(),'                try exl3_experts.promptBatch','                exl3_experts.trace_layer=li;\n                try exl3_experts.promptBatch'))
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
