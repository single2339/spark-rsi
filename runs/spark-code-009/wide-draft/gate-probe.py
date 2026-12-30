from pathlib import Path
import subprocess,tempfile,difflib,json
r=Path(__file__).parent;u=Path('runs/spark-code-001/upstream')
parent=Path('runs/spark-code-009/sparse-gate')
fs=json.loads((parent/'proposal.json').read_text())['source_files']
with tempfile.TemporaryDirectory() as d:
 d=Path(d)
 for f in fs:
    (d/f).parent.mkdir(parents=True,exist_ok=True);(d/f).write_bytes((u/f).read_bytes())
 subprocess.run(['/usr/bin/git','apply','-'],cwd=d,input=(parent/'candidate.patch').read_bytes(),check=True)
 s={f:(d/f).read_text() for f in fs}
f='zig/src/families/dsv41/exl3_experts.zig'
k=s[f]
i=k.index('    // gate and up: folded grouped_rows')
j=k.index('    // down: grid (1, D / 128',i)
start=k.index('    a = .{};',k.index('    const fold_gu =',i))
psi=k.index('    a = .{};\n    for ([_]u64{ sc.z, pick, ex.svh_g',start)
block=k[start:psi].replace('if (fold_gu) |fg| {','if (folded) {\n        const fg=fold_gu orelse return error.MissingKernel;')
block=block.replace('        if (n_d > 0) try launch(fg','        try aa.record(s);\n        if (n_d > 0) try launch(fg').replace('        if (n_gu > 0) try launch(mma','        try aa.record(s);\n        if (n_gu > 0) try launch(mma')
end=k[psi:j]
new=k[i:start]+r'''    const alloc = std.heap.page_allocator;
    const words = p*i;
    const gold=try alloc.alloc(u16,words);defer alloc.free(gold);
    const got=try alloc.alloc(u16,words);defer alloc.free(got);
    var aa=try cuda.Event.init(s.d,true);defer aa.deinit();
    var bb=try cuda.Event.init(s.d,true);defer bb.deinit();
    for([_]bool{false,true,true,false},0..) |folded,index| {
'''+block+'        try bb.record(s);\n'+end+r'''        try s.synchronize();
        const buf=if(index==0) gold else got;
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(buf.ptr,sc.xd,words*2),"read gate output");
        var diff:usize=0;
        var nonfinite:usize=0;
        for(buf,gold) |actual,wanted| {
            if(actual!=wanted) diff+=1;
            if(!std.math.isFinite(@as(f16,@bitCast(actual))) or !std.math.isFinite(@as(f16,@bitCast(wanted)))) nonfinite+=1;
        }
        std.debug.print("{{\"gate_replay\":{d},\"rows\":{d},\"ri\":{d},\"index\":{d},\"folded\":{},\"ms\":{d:.5},\"words\":{d},\"different\":{d},\"nonfinite\":{d}}}\n",
            .{measured_layer,r,range(ex.k2_gu[0],ex.k2_gu[1]),index,folded,try cuda.Event.elapsedMs(aa,bb),words,diff,nonfinite});
    }
'''
s[f]=(k[:i]+new+k[j:]).replace('pub const RoutedRows =','pub var measured_layer:usize=0;\npub const RoutedRows =',1)
f='zig/src/families/dsv41/model.zig'
key='                try exl3_experts.promptBatch'
assert s[f].count(key)==1
s[f]=s[f].replace(key,'                exl3_experts.measured_layer=li;\n'+key)
p=r/'trace.patch'; prev=p.read_bytes(); base=Path('domains/spark/patches/grouped-prefill-coalesce/candidate.patch').read_bytes()
assert prev.startswith(base)
p.write_bytes(''.join(line for f,src in s.items() for line in difflib.unified_diff((u/f).read_text().splitlines(True),src.splitlines(True),fromfile='a/'+f,tofile='b/'+f)).encode()+prev[len(base):])
