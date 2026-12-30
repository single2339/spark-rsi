"""Keep per-position oracle heads while replaying both gate implementations in one process."""
from pathlib import Path
import json,subprocess,tempfile,difflib
r=Path(__file__).parent
u=Path('runs/spark-code-001/upstream')
def apply(patch,root):
    names=[l[6:] for l in patch.splitlines() if l.startswith('--- a/')]
    for name in names:
        f=root/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes((u/name).read_bytes())
    subprocess.run(['/usr/bin/git','apply','-'],cwd=root,input=patch.encode(),check=True)
    return {f:(root/f).read_text() for f in names}
with tempfile.TemporaryDirectory() as d:
    diag=apply(Path('runs/spark-code-019/prefix/trace.patch').read_text(),Path(d))
    service=apply((r.parent/'service/candidate.patch').read_text(),Path(d))
cu='zig/kernels/cuda/experts_prefill.cu'; fam='zig/src/families/dsv41/';e=fam+'exl3_experts.zig';m=fam+'model.zig'
for f in [cu,e,fam+'weights.zig']:diag[f]=service[f]
diag[e]=diag[e].replace('var routed_kernel_seen =','pub var oracle_routed = false;\npub var oracle_layers: usize = 0;\nvar routed_kernel_seen =').replace('const use_routed = k.routed_module','const use_routed = oracle_routed and k.routed_module').replace('        if (!routed_kernel_seen.swap','        oracle_layers += 1;\n        if (!routed_kernel_seen.swap')
def region(s):return s.index('    pub fn fillGroup('),s.index('    /// The prompt',s.index('    pub fn fillGroup('))
old=diag[m];a,b=region(old);i,j=region(service[m]);body=service[m][i:j]
body=body.replace('        m.joinAhead();','''        if (m.eh) |*eh| eh.io = null;
        try m.stream.synchronize();
        budget_groups += 1;
        const arms = [_]bool{false,true,false,true,true,false,true,false,false,true};
        if (budget_groups > arms.len) return error.BadChunk;
        exl3_experts.oracle_routed = arms[budget_groups-1];
        exl3_experts.oracle_layers = 0;
        const started = m.now();
        m.joinAhead();''')
anchor='        for (inputs, states, 0..) |input, *state, i| {'
body=body.replace(anchor,'''        try m.stream.synchronize();
        const backbone = m.now();
        std.debug.print("{{\\"perfect_draft_backbone_ns\\":{d},\\"rows\\":{d},\\"routed_layers\\":{d},\\"arm\\":{d}}}\\n", .{backbone-started,total,exl3_experts.oracle_layers,@intFromBool(exl3_experts.oracle_routed)});
'''+anchor)
body=body.replace('                const replay = input.seq.len -| c.window;', '                const marker = std.mem.indexOfScalar(i32, input.seq, 128822) orelse return error.BadChunk;\n                const replay = (marker + 1) -| c.window;')
a2=old.index('            const last_prompt',old.index('            try prompt.head(e, ch);',a));b2=old.index('            if (m.dr)',a2)
head='            try prompt.head(e, ch);'
assert body.count(head)==1;body=body.replace(head,head+'\n'+old[a2:b2])
diag[m]=old[:a]+body+old[b:]
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((u/f).read_text().splitlines(True),s.splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f,s in sorted(diag.items())))
