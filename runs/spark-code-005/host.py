from pathlib import Path
d=Path(__file__).parent/'src/zig/src'
p=d/'core/lanes/backend.zig'
s=p.read_text().replace('        /// Draw the first token','        prefill_group: ?*const fn (ptr: *anyopaque, streams: []const *Stream) anyerror!void = null,\n        /// Draw the first token',1)
p.write_text(s)
p=d/'families/dsv41/lanes.zig'
s=p.read_text().replace('            .prefill = prefillFn,','            .prefill = prefillFn,\n            .prefill_group = prefillGroupFn,').replace('    pub fn prefillGroup(','''    fn prefillGroupFn(ptr: *anyopaque, streams: []const *lanes.Stream) anyerror!void {
        try of(ptr).prefillGroup(streams);
    }

    pub fn prefillGroup(''').replace('        self.staging = true;','''        var staged: usize = 0;
        errdefer for (streams[0..staged]) |stream| releaseFn(self, stream);
        self.staging = true;''').replace('            try prefillFnImpl(self, s);','''            prefillFnImpl(self, s) catch |err| {
                if (err == error.ContextFull or err == error.NoFreeSlot) {
                    for (streams[0..staged]) |stream| releaseFn(self, stream);
                    return;
                }
                return err;
            };
            staged += 1;''')
p.write_text(s)
p=d/'core/lane_host.zig'
s=p.read_text().replace('    fn admitOne(h: *LaneHost) bool {','''    fn admitOne(h: *LaneHost) bool {
        const batch = h.core.backend.vtable.prefill_group orelse return h.admitNext(null);
        // Only take short requests already waiting in FIFO order. No batching delay.
        h.lock();
        var count: usize = 0;
        var rows: usize = 0;
        for (h.queued.items) |job| {
            const r = job.request;
            if (count == 4 or count + h.admitted.items.len >= h.info_.lanes or
                r.images.len != 0 or r.prompt.len == 0 or r.prompt.len > 512 - rows) break;
            count += 1;
            rows += r.prompt.len;
        }
        h.unlock();
        if (count < 2 or rows < 64) return h.admitNext(null);
        var jobs: [4]*Job = undefined;
        var streams: [4]*lanes.Stream = undefined;
        var used: usize = 0;
        var progress = false;
        while (used < count) {
            var ready: ?*Job = null;
            if (!h.admitNext(&ready)) break;
            progress = true;
            const job = ready orelse break;
            jobs[used] = job;
            streams[used] = &job.stream;
            used += 1;
            // A cache lookup's saved entry is consumed before looking up another.
            if (job.entry != null) break;
        }
        if (used == 0) return progress;
        if (used >= 2) batch(h.core.backend.ptr, streams[0..used]) catch |err| {
            for (jobs[0..used]) |job| _ = h.drop(job, h.words(err));
            return true;
        };
        var again = true;
        for (jobs[0..used]) |job| {
            if (!h.startJob(job)) again = false;
        }
        return again;
    }

    fn admitNext(h: *LaneHost, staged: ?*?*Job) bool {''').replace('        if (h.loneFits(job)) return h.runLone(job, began);','''        if (staged) |next| {
            next.* = job;
            return true;
        }
        return h.startJob(job);
    }

    fn startJob(h: *LaneHost, job: *Job) bool {
        const r = job.request;
        const began = job.began;
        if (h.loneFits(job)) return h.runLone(job, began);''')
p.write_text(s)
