from pathlib import Path
import json,difflib
r=Path(__file__).parent
u=Path('runs/spark-code-001/upstream')
p=Path('runs/spark-code-009/parent-src')
meta=json.loads(Path('domains/spark/patches/grouped-prefill-coalesce/proposal.json').read_text())
base={f:(u/f).read_text() for f in meta['source_files']}
src={f:(p/f).read_text() for f in base}
def sub(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
f='zig/src/families/dsv41/prompt.zig'
s=src[f]
a=s.index('    // attn_in: wq_a')
b=s.index('    try tri_basic.rmsnorm',a)
s=s[:b]+'''    if (query_trace) |tr| {
        try e.ops.copyRows(e.s,ch.x,c.hidden*2,tr.x,c.hidden*2,c.hidden*2,n);
        try e.ops.copyRows(e.s,ch.qa,lay.wq_a.n*2,tr.qa,lay.wq_a.n*2,lay.wq_a.n*2,n);
        try e.ops.copyRows(e.s,ch.y,hd*2,tr.kv,hd*2,hd*2,n);
    }
'''+s[b:]
src[f]=sub(s,'/// mm of the chunk', (r/'projection.zig').read_text()+'/// mm of the chunk')
f='zig/src/families/dsv41/model.zig'
s=src[f]
a=s.index('    pub fn fillGroup('); prefix=s[:a];s=s[a:]
s=sub(s,'        var routed:','''        const qw=e.w.layers[0].wq_a.n;
        const packed_x=try arena.take(total*c.hidden*2);
        const ref=try arena.take(total*(qw+c.head_dim)*2);
        const observed=try arena.take(total*(qw+c.head_dim)*2);
        var items:[max_streams]prompt.QueryInput=undefined;
        var routed:''')
s=sub(s,'            ch.cap = n;', '''            items[item_count] = .{.x=try arena.take(n*c.hidden*2),.n=n};
            item_count+=1;
            ch.cap = n;''')
s=sub(s,'var items:[max_streams]prompt.QueryInput','var item_count:usize=0;\n        var items:[max_streams]prompt.QueryInput')
orig='                try prompt.attention(e, ch, &state.view'
s=sub(s,orig,'''                items[j].n=ch.n;
                prompt.query_trace=.{.x=items[j].x,.qa=ref+rows*qw*2,.kv=ref+layer_rows*qw*2+rows*c.head_dim*2};
'''+orig)
s=sub(s,'                try prompt.gather(e, ch, ch.pa, ch.ga);','                prompt.query_trace=null;\n                try prompt.gather(e, ch, ch.pa, ch.ga);')
s=sub(s,'            var rows: usize = 0;', '''            var layer_rows:usize=0;
            for (inputs,states) |input,state| layer_rows+=if(li==c.layers/2) @min(input.seq.len,c.window) else state.ch.n;
            if (e.w.layers[li].wq_a.n!=qw) return error.BadChunk;
            var rows: usize = 0;''')
s=sub(s,'            if (rows >= exl3_experts.exact_rows)', '''            if (rows!=layer_rows) return error.BadChunk;
            try prompt.queryReplay(e,&m.ch,li,items[0..inputs.len],rows,packed_x,ref,observed);
            if (rows >= exl3_experts.exact_rows)''')
src[f]=prefix+s
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff(base[f].splitlines(True),src[f].splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in src))
