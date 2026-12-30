import difflib,json
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
base=Path('runs/spark-code-024/parent-src')
source={n:(base/n).read_text() for n in json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())['source_files']}
f='zig/src/families/dsv41/round.zig'
s=(up/f).read_text()
at='    // the prefetch behind the experts:'
assert s.count(at)==1
s=s.replace(at,r'''    // Read the actual fp16 operands consumed by the native packed projections.
    if (e.two == null) {
        try e.s.synchronize();
        const allocator = std.heap.page_allocator;
        const count = R * sl;
        const tmp = try allocator.alloc(u16, count * @max(c.hidden, lay.experts.width));
        defer allocator.free(tmp);
        for ([_]u64{ ch.xsd.xg, ch.xsd.xu, ch.xsd.xd }, [_]usize{ c.hidden, c.hidden, lay.experts.width }, 0..) |ptr, width, part| {
            const data = tmp[0..count*width];
            if (width % 128 != 0) return error.UnexpectedProbeWidth;
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(data.ptr,ptr,data.len*2),"check exact packed-matrix input");
            var zeros:usize=0;
            var nonfinite:usize=0;
            var z16:usize=0;
            var z128:usize=0;
            var offset:usize=0;
            while (offset<data.len) : (offset+=128) {
                var all=true;
                for (0..8) |j| {
                    var any=false;
                    for (data[offset+j*16..][0..16]) |bits| {
                        const mag=bits & 0x7fff;
                        zeros+=@intFromBool(mag==0);
                        nonfinite+=@intFromBool(mag>=0x7c00);
                        any=any or mag!=0;
                    }
                    z16+=@intFromBool(!any);
                    all=all and !any;
                }
                z128+=@intFromBool(all);
            }
            std.debug.print("{{\"zero_layer\":{d},\"part\":{d},\"rows\":{d},\"count\":{d},\"zeros\":{d},\"z16\":{d},\"z128\":{d},\"nonfinite\":{d}}}\n",.{li,part,R,data.len,zeros,z16,z128,nonfinite});
        }
    }
'''+at)
source[f]=s
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),v.splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n,v in source.items()))
