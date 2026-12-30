from source import *

def record_windows(src):
    f='zig/src/families/dsv41/lanes.zig'
    key='            l.nheld = k;'
    replace(src,f,key,r'''            if (n == 1) {
                std.debug.print("{{\"draft\":{d},\"seed\":{d},\"ids\":[", .{q0[i],tokens[i]});
                for (0..k) |j| std.debug.print("{s}{d}", .{if(j==0) "" else ",",l.held[j]});
                std.debug.print("],\"conf\":[", .{});
                for (0..k) |j| std.debug.print("{s}{d:.5}", .{if(j==0) "" else ",",l.confs[j]});
                std.debug.print("]}}\n", .{});
            }
'''+key)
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

if __name__=='__main__':
    orig,parent=sources();src=parent.copy()
    record_windows(src)
    (Path(__file__).parent/'trace/trace.patch').write_bytes(patch(orig,src))
