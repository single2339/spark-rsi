            std.debug.print("{{\"verified_slot\":{d},\"q0\":{d},\"ids\":[", .{w.slot,w.start});
            for (w.ids, 0..) |id,k| std.debug.print("{s}{d}", .{ if (k==0) "" else ",", id });
            std.debug.print("]}}\n", .{});
