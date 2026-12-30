from source import *
r=Path(__file__).parent/'trace'
orig,parent=sources();src=parent.copy()
model='zig/src/families/dsv41/model.zig'
key='        if (dr.n == 8 and steps > 5 and !reported_wide_pass)'
replace(src,model,key,r'''        if (dr.n == 8 and tokens.len == 1 and m.graphs == null) {
            for ([_]usize{3,5,8}) |width| {
                dr.n = width;
                defer dr.n = 8;
                try dr.pass(&m.eng, &m.ch, pool, tokens, q0, slots, width, null);
                if (m.rank == 0) {
                    std.debug.print("{{\"shadow\":{d},\"q\":{d},\"seed\":{d},\"steps\":{d},\"ids\":[", .{width,q0[0],tokens[0],steps});
                    for (0..width) |j| std.debug.print("{s}{d}", .{if(j==0) "" else ",",dr.drafts[0][j]});
                    std.debug.print("],\"conf\":[", .{});
                    for (0..width) |j| std.debug.print("{s}{d:.4}", .{if(j==0) "" else ",",dr.confs[0][j]});
                    std.debug.print("]}}\n", .{});
                }
            }
        }
'''+key)
f='zig/src/families/dsv41/lanes.zig'
key='        const tokens: []const u32 = if (greedy) try m.roundArgmax(rows.ids.len) else &.{};'
replace(src,f,key,key+r'''
        if (windows.len == 1 and greedy) {
            const w=windows[0];
            std.debug.print("{{\"window\":\"{s}\",\"pos\":{d},\"plen\":{d},\"held\":{d},\"ids\":[", .{w.stream.id,w.stream.cache_len,w.stream.prompt_len,w.held});
            for (wins[0].ids,0..) |id,j| std.debug.print("{s}{d}", .{if(j==0) "" else ",",id});
            std.debug.print("],\"target\":[", .{});
            for (tokens,0..) |id,j| std.debug.print("{s}{d}", .{if(j==0) "" else ",",id});
            std.debug.print("]}}\n", .{});
        }''')
(r/'trace.patch').write_bytes(patch(orig,src))
