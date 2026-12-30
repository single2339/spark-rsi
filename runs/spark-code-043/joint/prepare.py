import difflib,json,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
orig=Path('runs/spark-code-034/joint/trace.patch').read_bytes()
inc=(r.parent/'service/increment.patch').read_text()
ns=[s[6:] for s in orig.decode().splitlines() if s.startswith('+++ b/')]
pref='zig/src/families/dsv41/';m=pref+'model.zig';e=pref+'exl3_experts.zig';p=pref+'prompt.zig'
with tempfile.TemporaryDirectory() as td:
 tree=Path(td)
 for n in ns:
    path=tree/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((up/n).read_bytes())
 subprocess.run(['git','apply','-'],cwd=tree,input=orig,check=True)
 subprocess.run(['git','apply','--include='+e,'-'],cwd=tree,input=inc.encode(),check=True)
 s=(tree/m).read_text()
 def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
 a=s.index('        const widths=[_]usize');b=s.index('        try m.stream.synchronize();',a)
 s=s[:a]+'''        const modes=[_]bool{false,true,false,true,false,true,true,false,true,false,true,false};
        const idx=joint_index; joint_index+=1;
        const mode=modes[idx%modes.len];
        const audit=(idx%modes.len)<2;
        const tile:usize=16;
        if (m.dr!=null) return error.BadChunk;
        var suffix=false;
'''+s[b:]
 # The old joint binary's mask audit is unrelated and would perturb one of the timed trials.
 a=s.index('            var premask:');b=s.index('            var rows:',a);s=s[:a]+s[b:]
 a=s.index('                if(idx==10) {');b=s.index('                rows += ch.n;',a);s=s[:a]+s[b:]
 a=s.index('            if(idx==10) {');b=s.index('            if (rows >= exl3_experts.exact_rows)',a);s=s[:a]+s[b:]
 key='                try exl3_experts.promptBatch(e.ex, e.s, e.w.layers[li].experts, m.ch.xs, ws, routed[0..inputs.len], c.swiglu_limit);'
 sub(key,'''                suffix=mode and li+1==c.layers;
                if(suffix) {
                    for(routed[0..inputs.len],inputs,states) |*g,input,st| {
                        const marker=std.mem.indexOfScalar(i32,input.seq,128822) orelse return error.BadChunk;
                        const skip=marker-st.ch.start;
                        if(skip>=g.rows) return error.BadChunk;
                        g.x+=skip*c.hidden*2;g.pick+=skip*e.slots()*4;g.wts+=skip*e.slots()*4;g.rows-=skip;
                    }
                }
                try exl3_experts.batchRows(e.ex,e.s,e.w.layers[li].experts,m.ch.xs,ws,routed[0..inputs.len],c.swiglu_limit,suffix);
                if(li+1==c.layers) {
                    var count:usize=0;for(routed[0..inputs.len]) |g| {count+=g.rows;}
                    std.debug.print("{{\\"final_rows\\":{d},\\"old\\":{d},\\"computed\\":{d}}}\\n",.{idx,rows,count});
                }''')
 key='                    try prompt.gather(e, ch, ch.pm, ch.gm);'
 # Use routed[j].rows even for the noncompacted case: rank stride stays correct.
 sub('                for (states) |*state| {\n                    const ch = &state.ch;\n'+key,'''                for (states,0..) |*state,j| {
                    const ch=&state.ch;
                    try e.comm.allGather(ch.pm,ch.gm,routed[j].rows*c.hidden,.f32,e.s);''')
 sub('            try prompt.verifyHead(e,ch,last-ch.start,tile,verifier);','''            var view=ch.*;
            const skip=last-ch.start;
            if(suffix) {
                view.h+=skip*c.hc*c.hidden*2;view.pre+=skip*c.hc*4;
                view.post+=skip*c.hc*4;view.comb+=skip*c.hc*c.hc*4;
                view.n-=skip;
            }
            try prompt.verifyHead(e,&view,if(suffix) 0 else skip,tile,verifier,audit,idx,i);''')
 (tree/m).write_text(s)
 s=(tree/p).read_text()
 sub('tile: usize, ws: VerificationHead) !void','tile: usize, ws: VerificationHead, audit:bool, group:usize, request:usize) !void')
 # Hash the vocabulary logits after the rank gather and before token selection; timing trials do no readback.
 sub('        try e.ops.argmaxRows(e.s, ws.row_order, vocab, vocab, rows, ws.ids + (off-first)*4);','''        if(audit) {
            const buf=try std.heap.page_allocator.alloc(u8,rows*vocab*4);
            defer std.heap.page_allocator.free(buf);
            try e.s.synchronize();
            try e.d.check(e.d.api.cuMemcpyDtoH_v2(buf.ptr,ws.row_order,buf.len),"audit full vocabulary");
            var digest:[32]u8=undefined;
            std.crypto.hash.sha2.Sha256.hash(buf,&digest,.{});
            std.debug.print("{{\\"logits_group\\":{d},\\"request\\":{d},\\"offset\\":{d},\\"bytes\\":{d},\\"sha256\\":\\"{x}\\"}}\\n",.{group,request,off-first,buf.len,&digest});
        }
        try e.ops.argmaxRows(e.s, ws.row_order, vocab, vocab, rows, ws.ids + (off-first)*4);''')
 (tree/p).write_text(s)
 (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in ns))
