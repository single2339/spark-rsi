pub const VerificationHead = struct {
    x: u64,
    local: u64,
    rank_order: u64,
    row_order: u64,
    ids: u64,
};

// Project the post-MoE rows at the true prompt boundary and at each proposed continuation.
// NCCL returns rank-major vocabulary slices. Restore row-major order before argmax.
pub fn verifyHead(e: *const Engine, ch: *Chunk, first: usize, tile: usize, ws: VerificationHead) !void {
    const c = e.c;
    const w = e.w.head;
    if (e.world != 2 or e.two != null or first >= ch.n) return error.BadChunk;
    if (ch.pending) {
        try tri_basic.hcPost(e.t, ch.gm, ch.h, ch.post, ch.comb, ch.h, e.world, ch.n, c.hidden);
        ch.pending = false;
    }
    var off = first;
    const vocab = w.n * e.world;
    while (off < ch.n) {
        const rows = @min(tile, ch.n - off);
        try tri_basic.collapseNorm(e.t, ch.h + off * c.hc * c.hidden * 2,
            ch.pre + off * c.hc * 4, e.w.norm, ws.x, c.eps, rows, c.hidden);
        try mmRows(e, ch, rows, w, ws.x, c.hidden, ws.local, .fp32, w.n);
        try e.comm.allGather(ws.local, ws.rank_order, rows * w.n, .f32, e.s);
        for (0..e.world) |rank| {
            try e.ops.copyRows(e.s, ws.rank_order + rank * rows * w.n * 4, w.n * 4,
                ws.row_order + rank * w.n * 4, vocab * 4, w.n * 4, rows);
        }
        try e.ops.argmaxRows(e.s, ws.row_order, vocab, vocab, rows, ws.ids + (off-first)*4);
        off += rows;
        if (off == ch.n)
            try e.ops.copyRows(e.s, ws.row_order + (rows-1)*vocab*4, vocab*4, ch.head_g, vocab*4, vocab*4, 1);
    }
}
