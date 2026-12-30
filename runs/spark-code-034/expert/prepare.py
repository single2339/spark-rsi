import difflib,json,subprocess,tempfile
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
    subprocess.run(['git','apply','-'],cwd=root,input=(r.parent/'joint/trace.patch').read_bytes(),check=True)
    f=root/'zig/src/families/dsv41'
    p=f/'exl3_experts.zig';s=p.read_text();a=s.index('pub fn prompt(');b=s.index('\n}',a);t=s[a:b]
    t=edit(t,'    var a: cuda.Args', '''    const mark: ?*[6]cuda.Event = if (joint_marks) |marks| blk: {
        if (joint_calls>=marks.len) return error.BadJointCalls;
        const m=&marks[joint_calls];
        joint_calls+=1;
        try m[0].record(s);
        break :blk m;
    } else null;
    var a: cuda.Args''')
    for i,anchor in enumerate(['try launch(k.rot_in,','try launch(mma,','try launch(k.gateup_epilogue,','try launch(down,','try launch(k.down_combine,'],1):
        off=t.index(';',t.index(anchor))+1
        t=t[:off]+f'\n    if (mark) |m| try m[{i}].record(s);'+t[off:]
    s=s[:a]+'''pub var joint_marks:?[][6]cuda.Event=null;
pub var joint_calls:usize=0;
pub fn routeSlice(g:RoutedRows, first:usize, n:usize, d:usize, slots:usize) RoutedRows {
    return .{.x=g.x+first*d*2,.pick=g.pick+first*slots*4,.wts=g.wts+first*slots*4,.out=g.out+first*d*4,.rows=n};
}
'''+t+s[b:];p.write_text(s)
    p=f/'model.zig';s=p.read_text()
    s=edit(s,'const widths=[_]usize{1,16,1,16,16,1,16,1,1,16,16,16};','const split_arms=[_]bool{false,true,false,true,true,false,true,false,false,true,false,false,false,true};')
    s=s.replace('joint_index >= widths.len','joint_index >= split_arms.len')
    s=edit(s,'const tile=widths[idx];','''const tile:usize=16;
        const split_experts=split_arms[idx];
        const timed_phases=idx>=12;
        var ev:[80][6]cuda.Event=undefined;
        var made:usize=0;
        defer {
            exl3_experts.joint_marks=null;
            for(0..made) |j| ev[j/6][j%6].deinit();
        }
        if(timed_phases) {
            for(&ev) |*group| for(group) |*event| {
                event.*=try cuda.Event.init(e.d,true);
                made+=1;
            };
            exl3_experts.joint_calls=0;
            exl3_experts.joint_marks=&ev;
        }''')
    s=edit(s,'        const ws=','        const ws=') if '        const ws=' in s else s
    s=edit(s,'        const verifier=','        const pad_dest=try arena.take(64*c.hidden*4);\n        const verifier=')
    key='                try exl3_experts.promptBatch(e.ex, e.s, e.w.layers[li].experts, m.ch.xs, ws, routed[0..inputs.len], c.swiglu_limit);'
    s=edit(s,key,'''                if (!split_experts) {
    '''+key+'''
                } else {
                    var prompt_parts:[max_streams]exl3_experts.RoutedRows=undefined;
                    var future_parts:[max_streams*2]exl3_experts.RoutedRows=undefined;
                    var future_count:usize=0;
                    var future_rows:usize=0;
                    for(inputs,states,routed[0..inputs.len],0..) |input,state,group,j| {
                        const boundary=(std.mem.indexOfScalar(i32,input.seq,128822) orelse return error.BadChunk)+1;
                        const np=boundary-state.ch.start;
                        if(np==0 or np>group.rows) return error.BadChunk;
                        prompt_parts[j]=exl3_experts.routeSlice(group,0,np,c.hidden,e.slots());
                        if(group.rows>np) {
                            future_parts[future_count]=exl3_experts.routeSlice(group,np,group.rows-np,c.hidden,e.slots());
                            future_count+=1;future_rows+=group.rows-np;
                        }
                    }
                    if(rows-future_rows<64 or future_rows==0) return error.BadChunk;
                    try exl3_experts.promptBatch(e.ex,e.s,e.w.layers[li].experts,m.ch.xs,ws,prompt_parts[0..inputs.len],c.swiglu_limit);
                    var pad:usize=0;
                    for(prompt_parts[0..inputs.len]) |group| {
                        if(future_rows+pad>=64) break;
                        const n=@min(64-future_rows-pad,group.rows);
                        var extra=exl3_experts.routeSlice(group,0,n,c.hidden,e.slots());
                        extra.out=pad_dest+pad*c.hidden*4;
                        future_parts[future_count]=extra;
                        future_count+=1;pad+=n;
                    }
                    try exl3_experts.promptBatch(e.ex,e.s,e.w.layers[li].experts,m.ch.xs,ws,future_parts[0..future_count],c.swiglu_limit);
                }''')
    key=r'        std.debug.print("{{\"joint_timing'
    s=edit(s,key,r'''        if(timed_phases) {
            const calls=exl3_experts.joint_calls;
            if(calls!=(if(split_experts) @as(usize,80) else @as(usize,40))) return error.BadJointCalls;
            for(ev[0..calls],0..) |events,j| {
                var rates:[5]f32=undefined;
                for(&rates,0..) |*v,h| v.*=try cuda.Event.elapsedMs(events[h],events[h+1]);
                std.debug.print("{{\"expert_sample\":{d},\"call\":{d},\"ms\":[{d:.6},{d:.6},{d:.6},{d:.6},{d:.6}]}}\n",.{idx,j,rates[0],rates[1],rates[2],rates[3],rates[4]});
            }
        }
'''+key)
    p.write_text(s)
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(root/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
