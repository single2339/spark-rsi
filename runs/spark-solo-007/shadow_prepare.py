from source import *
from trace_prepare import record_windows
r=Path(__file__).parent
orig,src=sources()
record_windows(src)
f='zig/src/families/dsv41/draft.zig';m='zig/src/families/dsv41/model.zig'
replace(src,f,'    noise: i64,','    noise: i64,\n    audit_mode: usize = 0,')
k='                for (0..n) |k| hb[r * bw + k] = @intCast(i * n + k);'
replace(src,f,k,'''                for (0..n) |k| {
                    const masked = switch (dr.audit_mode) {
                        1,2,4 => k >= dr.audit_mode,
                        6 => j == 0 and k > 0,
                        else => false,
                    };
                    hb[r*bw+k] = if (masked) -1 else @intCast(i*n+k);
                }
                if (dr.audit_mode == 7 and q0[i] >= 2) hv[2 * max_rows + r] -= 1;''')
k='        if (dr.n == 8 and steps > 5 and !reported_wide_pass)'
replace(src,m,k,r'''        if (dr.n == 8 and tokens.len == 1 and m.graphs == null and steps <= 3) {
            for ([_]usize{1,2,4,5,6,7,8}) |mode| {
                dr.n = switch (mode) { 4,5 => 5, 8 => 8, else => 3 };
                dr.audit_mode = mode;
                defer { dr.n = 8; dr.audit_mode = 0; }
                try dr.pass(&m.eng,&m.ch,pool,tokens,q0,slots,steps,null);
                if (m.rank == 0) std.debug.print("{{\"mode\":{d},\"q\":{d},\"seed\":{d},\"first\":{d}}}\n", .{mode,q0[0],tokens[0],dr.drafts[0][0]});
            }
        }
'''+k)
k='        dr.streams = N;'
replace(src,f,k,r'''        if (N == 1 and dr.audit_mode == 0 and dr.mk.world == 2 and e.two == null) {
            const nc = dr.mk.n_cols;
            const alloc = std.heap.page_allocator;
            const logits = try alloc.alloc(f32, nc);
            defer alloc.free(logits);
            const bias = try alloc.alloc(f16,nc);
            defer alloc.free(bias);
            try dr.mk.bias(e.t,dr.out,ts,dr.mk.none,dr.msc.stage,dr.mk.cols,1);
            try e.s.synchronize();
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(logits.ptr,dr.local,4*nc),"draft logits");
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(bias.ptr,dr.msc.stage,2*nc),"draft bias");
            var values: [8]f32 = @splat(-std.math.inf(f32));
            var ids: [8]usize = @splat(0);
            for (logits,bias,0..) |lg,bv,col| {
                const v=lg+@as(f32,bv);
                if (v<=values[7]) continue;
                var i: usize=7;
                while (i>0 and v>values[i-1]) : (i-=1) { values[i]=values[i-1]; ids[i]=ids[i-1]; }
                values[i]=v; ids[i]=col+dr.mk.seg0*nc;
            }
            std.debug.print("{{\"top\":{d},\"seed\":{d},\"best\":[", .{q0[0],tokens[0]});
            for (ids,values,0..) |id,v,j| std.debug.print("{s}[{d},{d:.6}]", .{if(j==0) "" else ",",id,v});
            std.debug.print("]}}\n", .{});
        }
'''+k)
(r/'shadow/trace.patch').write_bytes(patch(orig,src))
