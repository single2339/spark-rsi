        var host_counts:[385]i32=undefined;
        try s.synchronize();
        try s.d.check(s.d.api.cuMemcpyDtoH_v2(&host_counts,sc.counts,@sizeOf(@TypeOf(host_counts))),"expert member counts");
        var gu:usize=0;
        var dn:usize=0;
        var total:usize=0;
        for(host_counts) |count| {
            if(count<0 or count>r) return error.BadExpertCount;
            const members:usize=@intCast(count);
            total+=members;
            gu+=(members+mma_rows_gu-1)/mma_rows_gu;
            dn+=(members+rows_rows_d-1)/rows_rows_d;
        }
        if(total!=p or gu>n_gu or dn>n_d or gu==0 or dn==0) return error.BadExpertCount;
        n_gu=gu;
        n_d=dn;
        const Notice=struct {var seen=std.atomic.Value(bool).init(false);};
        if(!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic))
            std.debug.print("rsi exact expert tiles {d} {d}\n",.{gu,dn});
