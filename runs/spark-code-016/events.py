"""Third group only: enclose the real packed expert calls with CUDA events."""
def mark(body):
    def edit(old,new):
        nonlocal body
        assert body.count(old)==1
        body=body.replace(old,new)
    edit('    pub fn fillGroup(', '    var budget_groups: usize = 0;\n\n    pub fn fillGroup(')
    edit('        const started = m.now();','''        budget_groups += 1;
        const traced = budget_groups == 3;
        var events: [80]cuda.Event = undefined;
        var made: usize = 0;
        defer for (events[0..made]) |*ev| ev.deinit();
        if (traced) {
            if (c.layers != 40) return error.BadChunk;
            for (&events) |*event| {
                event.* = try cuda.Event.init(m.ctx.d, true);
                made += 1;
            }
        }
        const started = m.now();''')
    edit('            if (rows >= exl3_experts.exact_rows) {','            if (traced) try events[li*2].record(m.stream);\n            if (rows >= exl3_experts.exact_rows) {')
    edit('            for (states) |*state| {\n                const ch', '            if (traced) try events[li*2+1].record(m.stream);\n            for (states) |*state| {\n                const ch')
    edit('        const backbone = m.now();','''        const backbone = m.now();
        if (traced) {
            var expert_ms: f64 = 0;
            for (0..40) |li| expert_ms += try cuda.Event.elapsedMs(events[li*2],events[li*2+1]);
            std.debug.print("{{\\"full_answer_expert_ms\\":{d:.4}}}\\n", .{expert_ms});
        }''')
    return body
