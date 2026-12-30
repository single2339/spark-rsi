        // Diagnostic lane only. The native head and the target run normally.
        if (e.world != 2 or dr.mk.segs != 1 or dr.mk.lg_w != 0 or dr.mk.n_part > 1024) return error.BranchProbeGeometry;
        var branch_gather = MarkovGather{ .e = e, .dst = dr.mg };
        var branch_ids: @TypeOf(ho) = undefined;
        var tile_scores: [max_streams * 1024]f32 = undefined;
        var primary_scores: [max_streams][max_block]f32 = undefined;
        var second_scores: [max_streams]f32 = undefined;
        const cols = dr.mk.n_cols;
        // First replay all native winners as a control. Each later replay excludes
        // only the winning token at one position, then uses the new Markov prefix.
        for (0..steps + 1) |trial| {
            const fork = if (trial == 0) steps else trial - 1;
            var saved: [max_streams]f32 = undefined;
            var addr: [max_streams]u64 = @splat(0);
            if (fork < steps) {
                for (0..N) |i| {
                    const id: usize = @intCast(ho[i * ts + fork + 1]);
                    if (id / cols != dr.mk.seg0) continue;
                    addr[i] = dr.local + ((i * n + fork) * cols + id % cols) * 4;
                    try e.d.check(e.d.api.cuMemcpyDtoH_v2(&saved[i], addr[i], 4), "read native logit");
                    try e.d.check(e.d.api.cuMemsetD32Async(addr[i], 0xff800000, 1, e.s.handle), "exclude native winner");
                }
            }
            try prompt.upload(e, dr.out, &ho, N * ts * 8);
            for ((if (trial == 0) @as(usize, 0) else fork)..steps) |j| {
                const send = (try dr.mk.localBest(e.t, dr.local, dr.out, ts, N, n, j, dr.msc)) orelse return error.BranchProbeGeometry;
                const gathered = try MarkovGather.run(&branch_gather, send, N);
                try dr.mk.pick(e.t, gathered, e.world, dr.out, ts, N, j);
                if (trial == 0 or j == fork) {
                    try e.s.synchronize();
                    const parts = dr.mk.n_part;
                    try e.d.check(e.d.api.cuMemcpyDtoH_v2(&tile_scores, dr.msc.pv, N * parts * 4), "read Markov tile scores");
                    for (0..N) |i| {
                        const best = std.mem.max(f32, tile_scores[i * parts ..][0..parts]);
                        if (trial == 0) primary_scores[i][j] = best else second_scores[i] = best;
                    }
                }
            }
            try e.s.synchronize();
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(&branch_ids, dr.out, N * ts * 8), "read Markov replay");
            for (0..N) |i| {
                const offset = i * ts;
                if (!std.mem.eql(i64, ho[offset..][0..fork+1], branch_ids[offset..][0..fork+1])) return error.BranchPrefixChanged;
                if (trial == 0) continue;
                if (branch_ids[offset + fork + 1] == ho[offset + fork + 1]) return error.BranchWinnerUnchanged;
                std.debug.print("{{\"branch_slot\":{d},\"q0\":{d},\"anchor\":{d},\"fork\":{d},\"confidence\":{d:.6},\"local_primary\":{d:.6},\"local_secondary\":{d:.6},\"native\":[", .{ slots[i], q0[i], tokens[i], fork, hc[i * steps + fork], primary_scores[i][fork], second_scores[i] });
                for (ho[offset+1..][0..steps], 0..) |v, k| std.debug.print("{s}{d}", .{ if (k == 0) "" else ",", v });
                std.debug.print("],\"alternate\":[", .{});
                for (branch_ids[offset+1..][0..steps], 0..) |v, k| std.debug.print("{s}{d}", .{ if (k == 0) "" else ",", v });
                std.debug.print("]}}\n", .{});
                if (addr[i] != 0) try prompt.upload(e, addr[i], &saved[i], 4);
            }
            try e.s.synchronize();
        }
        try prompt.upload(e, dr.out, &ho, N * ts * 8);
        try e.s.synchronize();
