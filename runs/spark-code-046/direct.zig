                if (rows == total and rows <= m.ch.cap) {
                    SHADOW_BEFORE
                    try exl3_experts.prompt(e.ex, e.s, e.w.layers[li].experts, m.ch.xs,
                        batch_x, c.hidden, batch_pick, batch_wts, batch_out, rows, c.swiglu_limit);
                    SHADOW_AFTER
                    const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
                    if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true, .monotonic))
                        std.debug.print("rsi direct expert buffers\n", .{});
                } else {
                    PACKED
                }
