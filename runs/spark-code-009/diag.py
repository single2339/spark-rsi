from pathlib import Path
import json,difflib,subprocess,tempfile
r=Path(__file__).parent
u=Path('runs/spark-code-001/upstream');parent=Path('domains/spark/patches/grouped-prefill-coalesce')
meta=json.loads((parent/'proposal.json').read_text())
sources={f:(u/f).read_text() for f in meta['source_files']}
with tempfile.TemporaryDirectory() as d:
    d=Path(d)
    for f,s in sources.items():
        (d/f).parent.mkdir(parents=True,exist_ok=True);(d/f).write_text(s)
    subprocess.run(['/usr/bin/git','apply','-'],cwd=d,input=(parent/'candidate.patch').read_bytes(),check=True)
    changed={f:(d/f).read_text() for f in sources}
    for f,s in changed.items():
        p=r/'parent-src'/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
f='zig/src/families/dsv41/exl3_experts.zig';s=changed[f]
s=replace(s,'    rows: [3]?cuda.Function','    down_mma: [3][2]?cuda.Function = @splat(@splat(null)),\n    rows: [3]?cuda.Function')
anchor='                if (t[0] != codebook or t[3] != 1 or t[4] != 4) continue;'
s=replace(s,anchor,'''                if (t[0] == codebook and t[3] == 0 and (t[4] == 2 or t[4] == 6)) {
                    const fn_down = try fnByName(cb, name);
                    if (t[4] == 6) try fn_down.allowDynamicShared(64512);
                    k.down_mma[range(@intCast(t[1]), @intCast(t[2]))][@intFromBool(t[4] == 6)] = fn_down;
                    continue;
                }
'''+anchor)
s=replace(s,'pub const RoutedRows =',(r/'diag.zig').read_text()+'\npub const RoutedRows =')
i=s.index('pub fn prompt(k:');j=s.index("/// experts_grouped.cuh's DecodeEpi",i)
p=s[i:j]
p=replace(p,'    const down = k.rows[range(ex.k2_d[0], ex.k2_d[1])] orelse return error.MissingKernel;\n','')
p=p[:p.index('    // down: grid (1, D / 128')]+'''    try profileDown(k,s,ex,sc,pick,wts,out,r,n_gu,n_d,maxm);
}

'''
changed[f]=s[:i]+p+s[j:]
f='zig/src/families/dsv41/model.zig';s=changed[f]
anchor='                try exl3_experts.promptBatch'
changed[f]=replace(s,anchor,'                exl3_experts.trace_layer = li;\n                exl3_experts.trace_group = inputs.len;\n'+anchor)
patch=''.join(line for f in changed for line in difflib.unified_diff(sources[f].splitlines(True),changed[f].splitlines(True),fromfile='a/'+f,tofile='b/'+f))
(r/'trace.patch').write_text(patch)
