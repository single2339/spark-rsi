            const GatherReplay = struct {
                fn run(model: *Model, groups: []Group, count_rows: usize, arm: usize) !void {
                    const engine = &model.eng;
                    if (arm == 2) {
                        // promptBatch has just left the rank-local packed FP32 result in model.ch.pm.
                        if (count_rows < exl3_experts.exact_rows) return error.NoPackedOutput;
                        const d = engine.c.hidden;
                        try engine.comm.allGather(model.ch.pm, model.ch.gm, count_rows*d, .f32, engine.s);
                        var offset:usize=0;
                        for (groups) |g| {
                            const n=g.ch.n;
                            for (0..engine.world) |rank| {
                                const src=model.ch.gm+(rank*count_rows+offset)*d*4;
                                try engine.d.check(engine.d.api.cuMemcpyDtoDAsync_v2(g.ch.gm+rank*n*d*4,src,n*d*4,engine.s.handle),"unpack gathered partial");
                            }
                            offset+=n;
                        }
                    } else if (arm==1) {
                        try engine.comm.lib.check(engine.comm.lib.api.ncclGroupStart(),"ncclGroupStart");
                        {
                            errdefer _ = engine.comm.lib.api.ncclGroupEnd();
                            for (groups) |*g| try prompt.gather(engine,&g.ch,g.ch.pm,g.ch.gm);
                        }
                        try engine.comm.lib.check(engine.comm.lib.api.ncclGroupEnd(),"ncclGroupEnd");
                    } else {
                        for (groups) |*g| try prompt.gather(engine,&g.ch,g.ch.pm,g.ch.gm);
                    }
                }
            };
            const words=rows*c.hidden*e.world;
            const gold=try m.gpa.alloc(u32,words);
            defer m.gpa.free(gold);
            const got=try m.gpa.alloc(u32,words);
            defer m.gpa.free(got);
            const arms:usize=if(rows>=exl3_experts.exact_rows) 3 else 2;
            for (0..arms) |arm| {
                for(states) |state| try e.d.check(e.d.api.cuMemsetD32Async(state.ch.gm,0x7fc147ab,state.ch.n*c.hidden*e.world,e.s.handle),"poison destination");
                try GatherReplay.run(m,states,rows,arm);
                try e.s.synchronize();
                var off:usize=0;
                for(states) |state| {
                    const n=state.ch.n*c.hidden*e.world;
                    try e.d.check(e.d.api.cuMemcpyDtoH_v2(got[off..].ptr,state.ch.gm,n*4),"check gathered words");
                    off+=n;
                }
                if(off!=words) return error.BadGatherExtent;
                if(arm==0) {
                    if(std.mem.indexOfScalar(u32,got,0x7fc147ab)!=null) return error.UnwrittenGather;
                    @memcpy(gold,got);
                } else if (!std.mem.eql(u32,gold,got)) return error.DifferentGather;
            }
            var starts: [6]cuda.Event=undefined;
            var stops: [6]cuda.Event=undefined;
            for(0..2*arms) |i| {
                starts[i]=try cuda.Event.init(e.d,true);
                stops[i]=try cuda.Event.init(e.d,true);
            }
            defer { for(0..2*arms) |i| { starts[i].deinit(); stops[i].deinit(); } }
            for (0..2*arms) |rep| {
                const arm=((if(rep<arms) rep else 2*arms-1-rep)+li)%arms;
                try starts[rep].record(e.s);
                try GatherReplay.run(m,states,rows,arm);
                try stops[rep].record(e.s);
            }
            try e.s.synchronize();
            for (0..2*arms) |rep| {
                const arm=((if(rep<arms) rep else 2*arms-1-rep)+li)%arms;
                std.debug.print("{{\"gather_layer\":{d},\"arm\":{d},\"rep\":{d},\"rows\":{d},\"words\":{d},\"streams\":{d},\"ms\":{d:.6}}}\n",.{li,arm,rep,rows,words,states.len,try cuda.Event.elapsedMs(starts[rep],stops[rep])});
            }
            for(states) |*state| prompt.endLayer(&state.ch);
