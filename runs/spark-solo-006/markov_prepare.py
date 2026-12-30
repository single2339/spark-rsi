from source import *
r=Path(__file__).parent
orig,parent=sources();src=parent.copy()
# Include the same per-window recorder so records from both ranks have a common time index.
from trace_prepare import record_windows
record_windows(src)
f='zig/src/families/dsv41/draft.zig'
k='        dr.streams = N;'
replace(src,f,k,r'''        if (N == 1 and dr.mk.segs == 1 and dr.mk.world == 2 and e.two == null) {
            const nc = dr.mk.n_cols;
            const alloc = std.heap.page_allocator;
            const logits = try alloc.alloc(f32, nc);
            defer alloc.free(logits);
            const bias = try alloc.alloc(f16, nc);
            defer alloc.free(bias);
            const alphas = [_]f32{0, 0.5, 0.8, 1, 1.2, 1.5, 2};
            for (0..steps) |j| {
                try dr.mk.bias(e.t, dr.out + j*8, ts, dr.mk.none, dr.msc.stage, dr.mk.cols, 1);
                try e.s.synchronize();
                try e.d.check(e.d.api.cuMemcpyDtoH_v2(logits.ptr, dr.local + 4*j*nc, 4*nc), "read draft logits");
                try e.d.check(e.d.api.cuMemcpyDtoH_v2(bias.ptr, dr.msc.stage, 2*nc), "read draft bias");
                var values: [alphas.len]f32 = @splat(-std.math.inf(f32));
                var ids: [alphas.len]usize = @splat(0);
                for (logits,bias,0..) |lg,bv,i| {
                    inline for (alphas,0..) |a,b| {
                        const val=lg+a*@as(f32,bv);
                        if (val>values[b]) { values[b]=val; ids[b]=i+dr.mk.seg0*nc; }
                    }
                }
                std.debug.print("{{\"cal\":{d},\"j\":{d},\"prev\":{d},\"prod\":{d},\"best\":[", .{q0[0],j,ho[j],ho[j+1]});
                for (ids,values,0..) |id,v,b| std.debug.print("{s}[{d},{d:.7}]", .{if(b==0) "" else ",",id,v});
                std.debug.print("]}}\n", .{});
            }
        }
'''+k)
(r/'markov/trace.patch').write_bytes(patch(orig,src))
