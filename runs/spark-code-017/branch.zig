    if (e.world == 2 and e.two == null and c.hidden == 5120 and n > 128 and n <= 512 and groups <= 4) {
        const stripe: usize = 128;
        var row: usize = 0;
        while (row < n) : (row += stripe) {
            const count = @min(stripe, n - row);
            var xs: [4]u64 = undefined;
            var outputs: [4]u64 = undefined;
            var offset: usize = 0;
            for (lay.wo_a[0..groups], 0..) |wo, g| {
                xs[g] = ch.o + (row * hl * hd + g * gk) * 2;
                outputs[g] = ch.u + (row * uw + offset) * 2;
                offset += wo.n;
            }
            const ldx: [4]usize = @splat(hl * hd);
            const ldy: [4]usize = @splat(uw);
            const dtype: [4]exl3_linear.DType = @splat(.bf16);
            try grouped(e, ch, count, lay.wo_a[0..groups], xs[0..groups], ldx[0..groups], outputs[0..groups], ldy[0..groups], dtype[0..groups]);
        }
        try mm(e, ch, lay.wo_b, ch.u, uw, ch.pa, .fp32, c.hidden);
        return;
    }
