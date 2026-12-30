import json,sys,subprocess,tempfile
from pathlib import Path
from source import up,patch
r=Path(__file__).parent
arm=sys.argv[1]
read=lambda p:json.loads(Path(p).read_text())
dest=r/arm/'diagnostic';dest.mkdir(exist_ok=True)
pkg=r/arm;meta=read(pkg/'proposal.json')
orig={k:(up/k).read_text() for k in meta['source_files']}
rnd='zig/src/families/dsv41/round.zig'
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 for n,s in orig.items():
    f=root/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(s)
 subprocess.run(['git','apply','-'],cwd=root,input=(pkg/'candidate.patch').read_bytes(),check=True)
 inst=Path('runs/spark-code-002/instrument.patch').read_text()
 inst=inst.replace('-    } else try exl3_experts.decode(', '-    } else try exl3_experts.decodeTarget(').replace('R, c.swiglu_limit);\n+    } else {','R, c.swiglu_limit, e.world == 2);\n+    } else {')
 subprocess.run(['git','apply','-'],cwd=root,input=inst.encode(),check=True)
 src={k:(root/k).read_text() for k in orig}
s=src[rnd]
key='        for (&launches) |*l| {'
assert s.count(key)==1
s=s.replace(key,'''        const candidate = if (e.world == 2) exl3_experts.narrowGate(e.ex, lay.experts, ch.xsd.slots, R) else null;
        if (candidate) |f| try auditGate(e, rd, ch, li, &launches, f);
'''+key)
s=s.replace('.gate_up => e.ex.cp[l.range][0] orelse return error.MissingKernel,','.gate_up => candidate orelse e.ex.cp[l.range][0] orelse return error.MissingKernel,')
audit=r'''fn auditGate(e: *const Engine, rd: *Round, ch: *const Chunk, li: usize, launches: *[3]exl3_experts.DecodeLaunch, f: cuda.Function) !void {
    const State = struct { var done: [4][40]bool = @splat(@splat(false)); };
    if (li >= 40 or State.done[rd.r-1][li]) return;
    const mode = std.c.getenv("TF_DS_CLOCK_MARKS") orelse return;
    if (mode[0] != '0') return;
    State.done[rd.r-1][li] = true;
    const width = e.w.layers[li].experts.width;
    const slots = ch.xsd.slots;
    const pairs = rd.r * slots;
    const n = pairs * width;
    const gpa = std.heap.page_allocator;
    const a = try gpa.alloc(u16, n);
    defer gpa.free(a);
    const b = try gpa.alloc(u16, n);
    defer gpa.free(b);
    const picks = try gpa.alloc(i32,pairs);
    defer gpa.free(picks);
    const ref = e.ex.cp[launches[1].range][0] orelse return error.MissingKernel;
    for ([_]cuda.Function{ref, f}, [_][]u16{a,b}) |gate, out| {
        try cuda.launch.launch(e.ex.decode_prep, launches[0].cfg, e.s, &launches[0].args);
        try cuda.launch.launch(gate, launches[1].cfg, e.s, &launches[1].args);
        try e.s.synchronize();
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(out.ptr, ch.xsd.xd, n*2), "audit gate/up");
    }
    try e.d.check(e.d.api.cuMemcpyDtoH_v2(picks.ptr, rd.pick, pairs*4), "audit picks");
    var checked: usize = 0;
    var mismatch: usize = 0;
    for (picks,0..) |id,index| {
        if (id < 0 or @as(u32, @intCast(id)) >= e.w.layers[li].experts.count) continue;
        for (a[index*width..][0..width],b[index*width..][0..width]) |left,right| {
            checked += 1;
            if (left != right) mismatch += 1;
        }
    }
    std.debug.print("{{\"gate_audit\":true,\"layer\":{d},\"rows\":{d},\"checked\":{d},\"different\":{d}}}\n", .{li,rd.r,checked,mismatch});
}

'''
anchor='fn moe(e: *const Engine'
assert anchor in s
src[rnd]=s.replace(anchor,audit+anchor)
(dest/'trace.patch').write_bytes(patch(orig,src))
(dest/'build.py').write_bytes((r/'trace/build.py').read_bytes())
if '--prepare' not in sys.argv:subprocess.run([sys.executable,'-u',str(dest/'build.py')],check=True)
