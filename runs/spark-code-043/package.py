import difflib,hashlib,json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
meta=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())
names=sorted(meta['source_files'])
raw={n:(Path('runs/spark-code-001/upstream')/n).read_text() for n in names}
base={n:(Path('runs/spark-code-038/parent-source')/n).read_text() for n in names}
def sha(b):return hashlib.sha256(b).hexdigest()
def diff(a,b):return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names).encode()
assert sha(diff(raw,base))==meta['patch_sha256']
f='zig/src/families/dsv41/';m=f+'model.zig';e=f+'exl3_experts.zig'
for arm in ('service','shadow'):
    s=base.copy()
    def edit(n,a,b):
        assert s[n].count(a)==1,a
        s[n]=s[n].replace(a,b)
    # Keep the old row-count contract at all preexisting prompt entry points.
    key=next(l for l in s[e].splitlines() if l.startswith('pub fn promptBatch('))
    edit(e,key,key+'''
    return batchRows(k,s,ex,sc,ws,groups,limit,false);
}

'''+key.replace('promptBatch','batchRows').replace('limit: f32)','limit: f32, final_suffix: bool)'))
    edit(e,'or total < exact_rows)', 'or (!final_suffix and total < exact_rows))')
    edit(e,'try prompt(k, s, ex, sc, ws.x, d, ws.pick, ws.wts, ws.out, total, limit);','try promptRows(k, s, ex, sc, ws.x, d, ws.pick, ws.wts, ws.out, total, limit);')
    key=next(l for l in s[e].splitlines() if l.startswith('pub fn prompt('))
    edit(e,key,key+'''
    if (r < exact_rows) return error.NotAPromptChunk;
    return promptRows(k,s,ex,sc,x,x_stride,pick,wts,out,r,limit);
}

'''+key.replace('pub fn prompt(', 'fn promptRows('))
    edit(e,'if (r < exact_rows or r > sc.rows)', 'if (r == 0 or r > sc.rows)')
    anchor='        for (0..c.layers) |li| {\n            var rows: usize = 0;'
    edit(m,anchor,'        var final_suffix=false;\n'+anchor)
    key='                try exl3_experts.promptBatch(e.ex, e.s, e.w.layers[li].experts, m.ch.xs, ws, routed[0..inputs.len], c.swiglu_limit);'
    shadow1=shadow2=''
    if arm=='shadow':
        shadow1='''
                    try exl3_experts.promptBatch(e.ex,e.s,e.w.layers[li].experts,m.ch.xs,ws,routed[0..inputs.len],c.swiglu_limit);
                    const bytes=c.hidden*4;
                    const ref=try m.gpa.alloc(u8,bytes*inputs.len);
                    defer m.gpa.free(ref);
                    try e.s.synchronize();
                    for(routed[0..inputs.len],0..) |g,j| try e.d.check(e.d.api.cuMemcpyDtoH_v2(ref[j*bytes..].ptr,g.out+(g.rows-1)*bytes,bytes),"reference final row");'''
        shadow2='''
                    try e.s.synchronize();
                    const got=try m.gpa.alloc(u8,bytes);
                    defer m.gpa.free(got);
                    for(routed[0..inputs.len],0..) |g,j| {
                        try e.d.check(e.d.api.cuMemcpyDtoH_v2(got.ptr,g.out,bytes),"candidate final row");
                        if(!std.mem.eql(u8,got,ref[j*bytes..][0..bytes])) return error.FinalRowMismatch;
                    }
                    std.debug.print("{{\\"tail_check\\":{d},\\"kept\\":{d},\\"bytes\\":{d}}}\\n",.{rows,inputs.len,bytes*inputs.len});'''
    edit(m,key,'''                final_suffix=li+1==c.layers;
                if(final_suffix) {'''+shadow1+'''
                    // All cache updates and DSpark taps precede this FFN. The head consumes each last row.
                    for(routed[0..inputs.len]) |*g| {
                        const skip=g.rows-1;
                        g.x+=skip*c.hidden*2;
                        g.pick+=skip*e.slots()*4;
                        g.wts+=skip*e.slots()*4;
                        g.rows=1;
                    }
                    try exl3_experts.batchRows(e.ex,e.s,e.w.layers[li].experts,m.ch.xs,ws,routed[0..inputs.len],c.swiglu_limit,true);
                    const Notice=struct { var seen=false; };
                    if(!Notice.seen){std.debug.print("rsi final expert rows\\n",.{});Notice.seen=true;}'''+shadow2+'''
                } else {
    '''+key+'''
                }''')
    key='                    try prompt.gather(e, ch, ch.pm, ch.gm);'
    edit(m,key,'                    if(final_suffix) try e.comm.allGather(ch.pm,ch.gm,c.hidden,.f32,e.s) else try prompt.gather(e,ch,ch.pm,ch.gm);')
    key='            if (grouped_head) {\n                try prompt.lastHeadInput(e, ch,'
    edit(m,key,'''            var head_view=ch.*;
            if(final_suffix) {
                const skip=ch.n-1;
                head_view.h+=skip*c.hc*c.hidden*2;
                head_view.pre+=skip*c.hc*4;
                head_view.post+=skip*c.hc*4;
                head_view.comb+=skip*c.hc*c.hc*4;
                head_view.n=1;
            }
            if (grouped_head) {
                try prompt.lastHeadInput(e, &head_view,''')
    edit(m,'                try prompt.head(e, ch);','                try prompt.head(e, &head_view);')
    out=r/arm;out.mkdir(exist_ok=True)
    full,inc=diff(raw,s),diff(base,s)
    (out/'candidate.patch').write_bytes(full);(out/'increment.patch').write_bytes(inc)
    write_json(out/'proposal.json',{**meta,'target':'final-prompt-expert-rows','hypothesis':'Compute only consumed final-layer FFN rows with the original prefill projection kernels.','parent_sha256':meta['patch_sha256'],'patch_sha256':sha(full),'child_sha256':sha(inc)})
