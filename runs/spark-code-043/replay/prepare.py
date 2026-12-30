"""Factorial component bypass on the candidate verifier, always preserving all KV updates."""
import difflib,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent;up=Path('runs/spark-code-001/upstream')
patch=(r.parent/'joint/trace.patch').read_bytes()
files=[l[6:] for l in patch.decode().splitlines() if l.startswith('+++ b/')]
with tempfile.TemporaryDirectory() as td:
 tree=Path(td)
 for n in files:
    p=tree/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
 subprocess.run(['git','apply','-'],cwd=tree,input=patch,check=True)
 p=tree/'zig/src/families/dsv41/model.zig';s=p.read_text()
 def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
 a=s.index('        const modes=[_]bool');b=s.index('        const tile:usize',a)
 s=s[:a]+'''        const State=struct {
            var cache:?cuda.DeviceBuffer=null;
            var signature:u64=0;
        };
        // 0 captures, 1 executes normally, 2 replays local MoE, 3 replays both gathers, 4 replays both.
        const modes=[_]usize{0,1,2,3,4,1,2,4,3,2,3,1,4,3,4,2,1,4,1,3,2};
        const idx=joint_index; joint_index+=1;
        const phase=idx%modes.len;const arm=modes[phase];
        const mode=true;
        const audit=phase<5;
        const oracle_ex=arm==2 or arm==4;
        const oracle_comm=arm==3 or arm==4;
        var offsets:[4]usize=undefined;
        if(inputs.len!=4 or e.world!=2) return error.BadReplay;
        var offset:usize=0;
        var signature=std.hash.Wyhash.init(0);
        for(inputs,0..) |q,j| {
            offsets[j]=offset;offset+=q.seq.len;
            const length=q.seq.len; signature.update(std.mem.asBytes(&length)); signature.update(std.mem.sliceAsBytes(q.seq));
        }
        if(arm==0) {
            try e.s.synchronize();
            if(State.cache) |*old| old.free();
            State.cache=try cuda.DeviceBuffer.alloc(e.d,c.layers*2*total*e.world*c.hidden*4);
            State.signature=signature.final();
        } else if(State.cache==null or signature.final()!=State.signature) return error.BadReplay;
        const cache=State.cache.?.ptr;
'''+s[b:]
 key='                try prompt.gather(e, ch, ch.pa, ch.ga);'
 replace(key,'''                const ga=cache+((li*2)*total+offsets[j])*e.world*c.hidden*4;
                const bytes=ch.n*e.world*c.hidden*4;
                if(oracle_comm) {
                    try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(ch.ga,ga,bytes,e.s.handle),"replay gathered attention");
                } else {
                    try prompt.gather(e,ch,ch.pa,ch.ga);
                    if(arm==0) try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(ga,ch.ga,bytes,e.s.handle),"capture gathered attention");
                }''')
 key='                try exl3_experts.batchRows(e.ex,e.s,e.w.layers[li].experts,m.ch.xs,ws,routed[0..inputs.len],c.swiglu_limit,suffix);'
 replace(key,'''                if(!oracle_ex) {
                    try exl3_experts.batchRows(e.ex,e.s,e.w.layers[li].experts,m.ch.xs,ws,routed[0..inputs.len],c.swiglu_limit,suffix);
                } else if(!oracle_comm) {
                    for(routed[0..inputs.len],0..) |g,j| {
                        const gm=cache+((li*2+1)*total+offsets[j])*e.world*c.hidden*4;
                        const bytes=g.rows*c.hidden*4;
                        try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(g.out,gm+@as(usize,@intCast(m.rank))*bytes,bytes,e.s.handle),"replay local expert");
                    }
                }''')
 a=s.index('            {\n                try e.comm.lib.check',s.index('if(!oracle_ex)'));b=s.index('            for (states) |*state| prompt.endLayer',a)
 s=s[:a]+s[a:b].replace('            {\n','            if(!oracle_comm) {\n',1)+'''            if(arm==0 or oracle_comm) {
                for(states,0..) |*state,j| {
                    const gm=cache+((li*2+1)*total+offsets[j])*e.world*c.hidden*4;
                    const bytes=routed[j].rows*e.world*c.hidden*4;
                    if(arm==0) try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(gm,state.ch.gm,bytes,e.s.handle),"capture gathered experts")
                    else try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(state.ch.gm,gm,bytes,e.s.handle),"replay gathered experts");
                }
            }
'''+s[b:]
 replace('            try e.comm.lib.check(e.comm.lib.api.ncclGroupEnd(), "ncclGroupEnd");\n            if(arm==0 or oracle_comm)', '            if(!oracle_comm) try e.comm.lib.check(e.comm.lib.api.ncclGroupEnd(), "ncclGroupEnd");\n            if(arm==0 or oracle_comm)')
 p.write_text(s)
 (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in files))
