pub fn memberBytes(s: cuda.Stream, ex: weights.Experts, sc: DecodeScratch, r: usize, li: usize) !void {
    if (r>20 or ex.count!=385 or sc.slots!=7) return error.UnexpectedMemberShape;
    try s.synchronize();
    var places: i32 = 0;
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(&places,sc.count,4),"place count");
    if (places<1 or places>r*7) return error.BadPlaceCount;
    const n: usize = @intCast(places);
    var ids: [140]i32 = undefined;
    var members: [140*20]i32 = undefined;
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(&ids,sc.ids,n*4),"unique expert IDs");
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(&members,sc.members,n*r*4),"routed member tiles");
    var widths: [3][385]u32 = undefined;
    for ([_]u64{ex.gate_k2,ex.up_k2,ex.down_k2},0..) |ptr,i|
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(&widths[i],ptr,385*4),"expert bit widths");
    var seen: [385]bool = @splat(false);
    var base: [3]u64 = @splat(0);
    var extra: [3]u64 = @splat(0);
    var duplicate_places: usize = 0;
    var extra_shared: u64 = 0;
    for (ids[0..n],0..) |signed,place| {
        if (signed<0 or signed>=385) return error.BadExpertID;
        const id: usize = @intCast(signed);
        if (seen[id]) return error.RepeatedExpertID;
        seen[id]=true;
        var used: usize = 0;
        var empty = false;
        for (members[place*r..][0..r]) |code| {
            if (code<0) { empty=true; continue; }
            if (empty) return error.SparseMembers;
            used+=1;
        }
        if (used==0) return error.EmptyPlace;
        const tiles=(used+15)/16;
        duplicate_places+=tiles-1;
        for ([_]u64{@as(u64,ex.dims)*ex.width,@as(u64,ex.dims)*ex.width,@as(u64,ex.down_k)*ex.down_n},0..) |elems,i| {
            const size=elems*widths[i][id]/16;
            base[i]+=size;
            extra[i]+=size*(tiles-1);
            if (id==384) extra_shared+=size*(tiles-1);
        }
    }
    std.debug.print("{{\"rsi_member_layer\":{d},\"rows\":{d},\"places\":{d},\"duplicate_places\":{d},\"base\":[{d},{d},{d}],\"extra\":[{d},{d},{d}],\"extra_shared\":{d}}}\n",
        .{li,r,n,duplicate_places,base[0],base[1],base[2],extra[0],extra[1],extra[2],extra_shared});
}
