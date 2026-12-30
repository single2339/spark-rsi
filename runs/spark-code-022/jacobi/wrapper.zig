    // Diagnostic only: work on reserved scratch suffixes. Rebuild the real prompt
    // and its unmodified caches before returning control to the ordinary verifier.
    pub fn fillGroup(m: *Model, inputs: []const FillInput, logits: ?[]f32) !void {
        const width=24;
        const limit=96;
        if(inputs.len>max_streams or m.dr!=null) return error.BadJacobiConfig;
        var buf: [max_streams][512]i32=undefined;
        var verified:[max_streams]usize=@splat(0);
        var ended:[max_streams]bool=@splat(false);
        var predicted:[max_streams][24]i32=undefined;
        var begin:[max_streams]usize=undefined;
        var span:[max_streams]usize=undefined;
        for(inputs) |input| {
            if(input.slot>=max_streams or input.seq.len+limit>512 or input.seq[input.seq.len-1]!=128822) return error.BadJacobiConfig;
            @memset(&buf[input.slot],14);
            @memcpy(buf[input.slot][0..input.seq.len],input.seq);
        }
        const started=m.now();
        var sweep_index:usize=0;
        var calls:usize=0;
        while(sweep_index<limit):(sweep_index+=1) {
            var active:usize=0;
            var next:usize=0;
            while(next<inputs.len) {
                var batch:[max_streams]FillInput=undefined;
                var n:usize=0;
                var total:usize=0;
                while(next<inputs.len) {
                    const input=inputs[next];
                    const slot=input.slot;
                    if(ended[slot] or verified[slot]==limit) {next+=1;continue;}
                    const horizon=@min(width,limit-verified[slot]);
                    const extent=input.seq.len+verified[slot]+horizon-1;
                    if(total+extent>512) break;
                    span[slot]=horizon;
                    begin[slot]=input.seq.len+verified[slot]-1;
                    batch[n]=.{.slot=slot,.base=input.base,.seq=buf[slot][0..extent]};
                    total+=extent;
                    n+=1;
                    next+=1;
                }
                if(n==0) continue;
                active+=n;
                calls+=1;
                try m.jacobiSweep(batch[0..n],null,&begin,&predicted);
                for(batch[0..n]) |input| {
                    const slot=input.slot;
                    const first=begin[slot]+1;
                    const h=span[slot];
                    var gain:usize=0;
                    for(predicted[slot][0..h],0..) |token,j| {
                        gain+=1;
                        if(token==1) { ended[slot]=true;break; }
                        if(token!=buf[slot][first+j]) break;
                    }
                    std.debug.print("{{\"jacobi_slot\":{d},\"pass\":{d},\"call\":{d},\"from\":{d},\"gain\":{d},\"guess\":[",.{slot,sweep_index,calls,verified[slot],gain});
                    for(buf[slot][first..][0..h],0..) |v,j| std.debug.print("{s}{d}",.{if(j==0) "" else ",",v});
                    std.debug.print("],\"predicted\":[",.{});
                    for(predicted[slot][0..h],0..) |v,j| std.debug.print("{s}{d}",.{if(j==0) "" else ",",v});
                    std.debug.print("]}}\n",.{});
                    @memcpy(buf[slot][first..][0..h],predicted[slot][0..h]);
                    verified[slot]+=gain;
                }
            }
            if(active==0) break;
        }
        std.debug.print("{{\"jacobi_calls\":{d},\"elapsed_ns\":{d}}}\n",.{calls,m.now()-started});
        try m.jacobiSweep(inputs,logits,null,null);
    }

