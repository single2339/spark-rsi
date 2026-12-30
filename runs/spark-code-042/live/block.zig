    var pass_no:usize=0;
    var observed:[4][160]u32=undefined;
    pub fn fillGroup(m:*Model, inputs:[]const FillInput, logits:?[]f32) !void {
        if(inputs.len!=4) return error.LiveShape;
        // Groups 0/1 run normal blocks. Group 2 is a fault-injection check of target correction.
        const group=pass_no;pass_no+=1;
        const began=m.now();
        var buf:[4][256]i32=undefined;
        var seq:[4]FillInput=undefined;
        var answer:[4][96]u32=undefined;
        var committed:[4]usize=@splat(0);
        var done:[4]bool=@splat(false);
        var total_draft:usize=0;var accepted:usize=0;var corrections:usize=0;var waves:usize=0;
        var draft_ns:u64=0;var verify_ns:u64=0;
        for(inputs,0..) |q,j| {
            if(q.seq.len>155 or q.seq[q.seq.len-1]!=128822) return error.LiveShape;
            @memcpy(buf[j][0..q.seq.len],q.seq);
            seq[j]=q;
        }
        while(!std.mem.allEqual(bool,&done,true)) {
            if(waves>=96) return error.LiveLimit;
            var n:[4]usize=@splat(0);
            var proposed:[4][3]u32=undefined;
            var frozen=done;
            const td=m.now();
            for(0..3) |step| {
                if(std.mem.allEqual(bool,&frozen,true)) break;
                for(inputs,0..) |q,j| seq[j].seq=buf[j][0..q.seq.len+committed[j]+n[j]];
                try m.livePass(&seq,null,1);
                for(inputs,0..) |q,j| {
                    if(frozen[j]) continue;
                    const token=if(group==2 and waves==0 and step==0 and j==0) @as(u32,42) else observed[j][committed[j]+n[j]];
                    proposed[j][n[j]]=token;
                    buf[j][q.seq.len+committed[j]+n[j]]=@intCast(token);
                    n[j]+=1;total_draft+=1;
                    if(token==1) frozen[j]=true;
                }
            }
            draft_ns+=m.now()-td;
            for(inputs,0..) |q,j| seq[j].seq=buf[j][0..q.seq.len+committed[j]+n[j]];
            const tv=m.now();
            try m.livePass(&seq,logits,0);
            verify_ns+=m.now()-tv;
            for(inputs,0..) |q,j| {
                if(done[j]) continue;
                const start=committed[j];
                for(0..n[j]+1) |step| {
                    const target=observed[j][start+step];
                    const matches=step<n[j] and target==proposed[j][step];
                    if(matches) accepted+=1 else if(step<n[j]) {corrections+=1;}
                    if(committed[j]>=96) return error.LiveLimit;
                    answer[j][committed[j]]=target;
                    buf[j][q.seq.len+committed[j]]=@intCast(target);
                    committed[j]+=1;
                    if(target==1) {done[j]=true;break;}
                    if(!matches) break;
                }
            }
            waves+=1;
        }
        const elapsed=m.now()-began;
        for(0..4) |j| {
            var text:[640]u8=undefined;
            const bytes=std.mem.sliceAsBytes(answer[j][0..committed[j]]);
            std.debug.print("{{\"live_group\":{d},\"stream\":{d},\"ids\":\"{s}\"}}\n",.{group,j,std.base64.standard.Encoder.encode(&text,bytes)});
        }
        std.debug.print("{{\"live_timing\":{d},\"drafted\":{d},\"accepted\":{d},\"corrections\":{d},\"waves\":{d},\"draft_ns\":{d},\"verify_ns\":{d},\"total_ns\":{d}}}\n",.{group,total_draft,accepted,corrections,waves,draft_ns,verify_ns,elapsed});
    }
