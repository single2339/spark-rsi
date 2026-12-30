    pub fn prefillGroup(self: *Lanes, streams: []const *lanes.Stream) !void {
        const m = self.m;
        if (streams.len < 2 or streams.len > max_streams or m.world != 2 or m.eng.two != null) return;
        var total: usize = 0;
        for (streams) |s| {
            const n = s.prompt().len;
            if (s.images.len != 0 or s.reuse.saved != null or n == 0 or n > 512 - total) return;
            total += n;
        }
        if (total < 64) return;
        var inputs: [max_streams]Model.FillInput = undefined;
        self.staging = true;
        defer self.staging = false;
        for (streams, 0..) |s, j| {
            try prefillFnImpl(self, s);
            const lane = self.streams.get(s).?;
            inputs[j] = .{ .slot = lane.slot, .base = lane.base, .seq = self.seqs[lane.slot].items };
        }
        if (try self.begin(.fill_group)) {
            try self.wire.int(self.gpa, u32, @intCast(streams.len));
            for (inputs[0..streams.len]) |input| {
                try self.wire.int(self.gpa, u32, @intCast(input.slot));
                try self.wire.int(self.gpa, u64, input.base);
            }
            try self.flush();
        }
        const vocab = m.cfg.vocab;
        const logits = try self.gpa.alloc(f32, vocab * streams.len);
        defer self.gpa.free(logits);
        try m.fillGroup(inputs[0..streams.len], logits);
        for (streams, 0..) |s, j| {
            const lane = self.streams.getPtr(s).?;
            lane.first = self.take(try draw(logits[j * vocab ..][0..vocab], s.prompt().len, s.sampling));
            lane.prefetched = true;
        }
    }

