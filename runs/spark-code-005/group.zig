    pub const FillInput = struct { slot: usize, base: usize, seq: []const i32 };

    pub fn fillGroup(m: *Model, inputs: []const FillInput, logits: ?[]f32) !void {
        const e = &m.eng;
        const c = e.c;
        const Group = struct { ch: prompt.Chunk, view: prompt.Caches, shared: prompt.Shared = .{} };
        var total: usize = 0;
        if (inputs.len < 2 or inputs.len > max_streams or e.two != null) return error.BadChunk;
        for (inputs) |input| {
            if (input.seq.len == 0 or input.seq.len > 512 - total or input.slot >= m.streams) return error.BadChunk;
            total += input.seq.len;
        }
        m.joinAhead();
        m.fill_seq = &.{};
        var arena = try prompt.Arena.init(e.d, 0);
        defer arena.deinit();
        defer m.stream.synchronize() catch {};
        const states = try m.gpa.alloc(Group, inputs.len);
        defer m.gpa.free(states);
        var routed: [max_streams]exl3_experts.RoutedRows = undefined;
        for (inputs, states) |input, *state| {
            const n = input.seq.len;
            state.* = .{ .ch = m.ch, .view = try m.caches.view(e, input.slot, input.base) };
            const ch = &state.ch;
            ch.cap = n;
            ch.spans = &.{};
            ch.ids = try arena.take(n * 8);
            ch.pos0 = try arena.take(n * 8);
            ch.h = try arena.take(n * c.hc * c.hidden * 2);
            ch.h_alt = try arena.take(n * c.hc * c.hidden * 2);
            ch.pre = try arena.take(n * c.hc * 4);
            ch.pre_a = try arena.take(n * c.hc * 4);
            ch.pre_f = try arena.take(n * c.hc * 4);
            ch.post = try arena.take(n * c.hc * 4);
            ch.comb = try arena.take(n * c.hc * c.hc * 4);
            ch.x = try arena.take(n * c.hidden * 2);
            ch.pick = try arena.take(n * e.slots() * 4);
            ch.wts = try arena.take(n * e.slots() * 4);
            ch.pm = try arena.take(n * c.hidden * 4);
            ch.gm = try arena.take(n * e.world * c.hidden * 4);
            ch.cidx = try arena.take(n * c.index_topk * 8);
            if (ch.pool != 0) ch.pool = try arena.take(n * ch.pool_ms);
            ch.taps = try arena.take(n * c.hidden * 2 * @max(1, c.dspark_taps.slice().len));
            for (input.seq, 0..) |id, j| m.ids64[j] = id;
            try prompt.begin(e, ch, m.ids64[0..n], 0, m.host_pos);
        }
        for (0..c.layers) |li| {
            var rows: usize = 0;
            for (inputs, states, 0..) |input, *state, j| {
                const ch = &state.ch;
                const replay = input.seq.len -| c.window;
                if (li == c.layers / 2 and !try prompt.replayCut(e, ch, &state.view, &state.shared, li, replay, m.host_pos)) return error.BadChunk;
                if (e.w.layers[li].engram_wkv != null) {
                    const eh = if (m.eh) |*host| host else return error.NoEngramTables;
                    eh.ahead_ready = .{ false, false };
                    eh.ahead_err = null;
                    try prompt.engramApply(e, ch, eh, li, input.seq);
                }
                if (m.dr != null) if (std.mem.indexOfScalar(u16, c.dspark_taps.slice(), @intCast(li))) |tap| try prompt.tap(e, ch, tap);
                try prompt.attnMixes(e, ch, li);
                try prompt.attention(e, ch, &state.view, &state.shared, li, m.rings[li] + input.slot * e.ringBytes(), if (li >= c.layers / 2) replay else 0, li == c.layers / 2);
                try prompt.gather(e, ch, ch.pa, ch.ga);
                try prompt.ffnMixes(e, ch, li);
                try prompt.routeMoe(e, ch, li);
                routed[j] = .{ .x = ch.x, .pick = ch.pick, .wts = ch.wts, .out = ch.pm, .rows = ch.n };
                rows += ch.n;
            }
            if (rows >= exl3_experts.exact_rows) {
                const ws: exl3_experts.RoutedRows = .{ .x = m.ch.x, .pick = m.ch.pick, .wts = m.ch.wts, .out = m.ch.pm, .rows = m.ch.cap };
                try exl3_experts.promptBatch(e.ex, e.s, e.w.layers[li].experts, m.ch.xs, ws, routed[0..inputs.len], c.swiglu_limit);
            } else {
                for (states) |*state| try prompt.applyMoe(e, &state.ch, li);
            }
            for (states) |*state| {
                const ch = &state.ch;
                try prompt.gather(e, ch, ch.pm, ch.gm);
                prompt.endLayer(ch);
            }
        }
        for (inputs, states, 0..) |input, *state, i| {
            const ch = &state.ch;
            try prompt.head(e, ch);
            if (m.dr) |*dr| {
                const dw = c.hidden;
                for (0..c.dspark_taps.slice().len) |j| try e.ops.copyRows(e.s, prompt.tapRows(e, ch, j), dw * 2, dr.at + j * dw * 2, dr.taps_w * 2, dw * 2, ch.n);
                try dr.absorb(e, ch, &m.dpool.?, input.slot, dr.at, ch.n, ch.start);
            }
            if (logits) |out| {
                const host = try m.promptLogitsHost();
                @memcpy(out[i * host.len ..][0..host.len], host);
            }
        }
        try m.stream.synchronize();
        std.debug.print("{{\"group_prefill\":{d},\"input_rows\":{d}}}\n", .{ inputs.len, total });
    }

