import subprocess,tempfile,json,difflib
from pathlib import Path
r=Path(__file__).parent;up=Path('runs/spark-code-001/upstream')
names=json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())['source_files']
def edit(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
with tempfile.TemporaryDirectory() as path:
    root=Path(path)
    for n in names:
        p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],cwd=root,input=Path('runs/spark-code-031/clock/trace.patch').read_bytes(),check=True)
    f=root/'zig/src/families/dsv41';p=f/'lanes_main.zig'
    s=p.read_text();s=edit(s,'    const arms=[_]i64{2,3,2,3,3,2,3,2,2,3};','')
    p.write_text(edit(s,'cfg.k.draft_slack=arms[admitted/4];','cfg.k.draft_slack=2;'))
    p=f/'lanes.zig';s=p.read_text();p.write_text(edit(s,'n > 512 - total','n > @min(640, m.ch.cap) - total'))
    p=f/'prompt.zig';s=p.read_text();p.write_text(edit(s,'/// A layer\'s end:',(r/'head.zig').read_text()+'\n/// A layer\'s end:'))
    p=f/'model.zig';s=p.read_text();i=s.index('    pub fn fillGroup(');j=s.index('\n    }',i);t=s[i:j]
    t=edit(t,'input.seq.len > 512 - total','input.seq.len > @min(640,m.ch.cap) - total')
    t=edit(t,'        m.joinAhead();','''        const widths=[_]usize{1,16,1,16,16,1,16,1,1,16,16,16};
        if (joint_index >= widths.len or m.dr != null) return error.BadChunk;
        const idx=joint_index;
        joint_index+=1;
        const tile=widths[idx];
        try m.stream.synchronize();
        const began=m.now();
        m.joinAhead();''')
    t=edit(t,'        const states =','''        const verifier=prompt.VerificationHead{
            .x=try arena.take(16*c.hidden*2),
            .local=try arena.take(16*e.w.head.n*4),
            .rank_order=try arena.take(16*m.vocab*4),
            .row_order=try arena.take(16*m.vocab*4),
            .ids=try arena.take(640*4),
        };
        const states =''')
    t=edit(t,'const replay = input.seq.len -| c.window;','const last_prompt=std.mem.indexOfScalar(i32,input.seq,128822) orelse return error.BadChunk;\n                const replay = (last_prompt+1) -| c.window;')
    t=edit(t,'            var rows: usize = 0;', '''            var premask:[49]u8=@splat(0);
            var futmask:[49]u8=@splat(0);
            var rows: usize = 0;''')
    t=edit(t,'                rows += ch.n;',r'''                if(idx==10) {
                    var picks:[640*7]i32=undefined;
                    if(e.slots()!=7 or ch.n>640) return error.BadChunk;
                    try m.stream.synchronize();
                    try m.ctx.d.check(m.ctx.d.api.cuMemcpyDtoH_v2(&picks,ch.pick,ch.n*7*4),"read joint route");
                    for(0..ch.n) |row| {
                        const mask=if(ch.start+row<=last_prompt) &premask else &futmask;
                        for(picks[row*7..][0..7]) |id| {
                            if(id<0 or id>=385) return error.BadChunk;
                            const u:usize=@intCast(id);
                            mask[u/8]|=@as(u8,1)<<@intCast(u%8);
                        }
                    }
                }
                rows += ch.n;''')
    t=edit(t,'            if (rows >= exl3_experts.exact_rows)',r'''            if(idx==10) {
                var a:[80]u8=undefined;
                var b:[80]u8=undefined;
                const enc=std.base64.standard.Encoder;
                std.debug.print("{{\"joint_layer\":{d},\"prompt\":\"{s}\",\"future\":\"{s}\"}}\n",.{li,enc.encode(&a,&premask),enc.encode(&b,&futmask)});
            }
            if (rows >= exl3_experts.exact_rows)''')
    t=edit(t,'        for (inputs, states, 0..) |input, *state, i| {','''        try m.stream.synchronize();
        const trunk=m.now();
        for (inputs, states, 0..) |input, *state, i| {''')
    t=edit(t,'            try prompt.head(e, ch);',r'''            const last=std.mem.indexOfScalar(i32,input.seq,128822) orelse return error.BadChunk;
            if(last<ch.start or last>=input.seq.len) return error.BadChunk;
            try prompt.verifyHead(e,ch,last-ch.start,tile,verifier);
            var predicted:[640]u32=undefined;
            const n=input.seq.len-last;
            try m.stream.synchronize();
            try m.ctx.d.check(m.ctx.d.api.cuMemcpyDtoH_v2(&predicted,verifier.ids,n*4),"joint target tokens");
            var buf:[3440]u8=undefined;
            std.debug.print("{{\"joint_group\":{d},\"stream\":{d},\"tokens\":\"{s}\"}}\n",.{idx,i,std.base64.standard.Encoder.encode(&buf,std.mem.sliceAsBytes(predicted[0..n]))});''')
    t=edit(t,'        std.debug.print("{{\\"group_prefill',r'''        std.debug.print("{{\"joint_timing\":{d},\"tile\":{d},\"rows\":{d},\"trunk_ns\":{d},\"full_ns\":{d}}}\n",.{idx,tile,total,trunk-began,m.now()-began});
        std.debug.print("{{\"group_prefill''')
    p.write_text(s[:i]+'    var joint_index:usize=0;\n'+t+s[j:])
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(root/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
