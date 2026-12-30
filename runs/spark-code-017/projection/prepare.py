"""Isolate the model-selected wo_a edit with same-activation ABBA/BAAB replay."""
from pathlib import Path
import difflib
r=Path(__file__).parent
d='zig/src/families/dsv41/prompt.zig'
before=(r.parent/'src'/d).read_text()
a=before.index('    var col: usize = 0;',before.index('// wo_a:'))
b=before.index('    if (e.two) |t| return t.woB',a)
original=before[a:b]
long=original[original.index('        for (lay.wo_a'):original.index('    } else {')]
candidate=(r.parent/'branch.zig').read_text()
assert 'try mm(e, ch, lay.wo_b' in candidate
candidate=candidate[candidate.index('        const stripe:'):candidate.index('        try mm(e, ch, lay.wo_b')]
test='''    if (group_trace != null and e.world == 2 and e.two == null and c.hidden == 5120 and n > 128 and n <= 512 and groups <= 4) {
        var timer_start = try cuda.Event.init(e.d,true);
        defer timer_start.deinit();
        var end = try cuda.Event.init(e.d,true);
        defer end.deinit();
        const allocator=std.heap.page_allocator;
        const reference=try allocator.alloc(u16,n*uw);
        defer allocator.free(reference);
        const output=try allocator.alloc(u16,n*uw);
        defer allocator.free(output);
        try e.s.synchronize();
        try e.d.check(e.d.api.cuMemcpyDtoH_v2(reference.ptr,ch.u,reference.len*2),"reference");
        for (0..4) |rep| {
            const alt = if (li % 2 == 0) rep == 1 or rep == 2 else rep == 0 or rep == 3;
            try timer_start.record(e.s);
            if (alt) {
                CANDIDATE
            } else {
                col=0;
                CONTROL
            }
            try end.record(e.s);
            try end.synchronize();
            const ms=try cuda.Event.elapsedMs(timer_start,end);
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(output.ptr,ch.u,output.len*2),"observed");
            var different: usize=0;
            var nonfinite: usize=0;
            for (reference,output) |x,y| {
                if (x!=y) different+=1;
                if ((x & 0x7f80)==0x7f80 or (y & 0x7f80)==0x7f80) nonfinite+=1;
            }
            std.debug.print("{{\\"wo_a_layer\\":{d},\\"n\\":{d},\\"alt\\":{},\\"rep\\":{d},\\"ms\\":{d:.6},\\"different\\":{d},\\"nonfinite\\":{d},\\"words\\":{d}}}\\n", .{li,n,alt,rep,ms,different,nonfinite,output.len});
        }
        try upload(e,ch.u,reference.ptr,reference.len*2);
        try e.s.synchronize();
    }
'''.replace('CANDIDATE',candidate).replace('CONTROL',long)
p=before[:b]+test+before[b:]
base=Path('runs/spark-code-001/upstream')/d
delta=''.join(difflib.unified_diff(base.read_text().splitlines(True),p.splitlines(True),fromfile='a/'+d,tofile='b/'+d))
patch=(r.parent/'trace.patch').read_text()
i=patch.index('--- a/'+d+'\n');j=patch.find('\n--- a/',i)
patch=patch[:i]+delta+(patch[j+1:] if j>=0 else '')
(r/'trace.patch').write_text(patch)
