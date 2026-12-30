import difflib,json,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
names=json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())['source_files']
def edit(s,b,c):
    assert s.count(b)==1,b
    return s.replace(b,c)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for n in names:
        p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],cwd=root,input=Path('runs/spark-code-031/clock/trace.patch').read_bytes(),check=True)
    fam=root/'zig/src/families/dsv41'
    p=fam/'prompt.zig';s=p.read_text();line='    try mm(e, ch, lay.wq_b, ch.qr, lay.wq_a.n, ch.q, .bf16, hl * hd);'
    s=edit(s,line,line+'''
    if(qb_capture) |item| {
        const k=lay.wq_a.n;
        try e.ops.copyRows(e.s,ch.qr,k*2,item.input,k*2,k*2,n);
        try e.ops.copyRows(e.s,ch.q,hl*hd*2,item.reference,hl*hd*2,hl*hd*2,n);
    }''')
    p.write_text(edit(s,'/// mm of the chunk',(r/'probe.zig').read_text()+'\n/// mm of the chunk'))
    p=fam/'model.zig';full=p.read_text();a=full.index('    pub fn fillGroup(');b=full.index('\n    }',a)
    s=full[a:b]
    s=edit(s,'        var routed:', '''        const kqb=e.w.layers[0].wq_a.n;
        const nqb=e.heads()*c.head_dim;
        const packed_input=try arena.take(128*kqb*2);
        const combined=try arena.take(128*nqb*2);
        const observed=try arena.take(total*nqb*2);
        var qi:[max_streams]prompt.QBItem=undefined;
        var count:usize=0;
        var routed:''')
    s=edit(s,'            ch.cap = n;','''            qi[count]=.{.input=try arena.take(n*kqb*2),.reference=try arena.take(n*nqb*2),.rows=n};
            count+=1;
            ch.cap = n;''')
    s=edit(s,'                try prompt.attention(e, ch, &state.view','''                qi[j].rows=ch.n;
                prompt.qb_capture=qi[j];
                try prompt.attention(e, ch, &state.view''')
    s=edit(s,'                try prompt.gather(e, ch, ch.pa, ch.ga);','                prompt.qb_capture=null;\n                try prompt.gather(e, ch, ch.pa, ch.ga);')
    key='            if (rows >= exl3_experts.exact_rows)'
    s=edit(s,key,'            try prompt.qbReplay(e,&m.ch,li,qi[0..count],packed_input,combined,observed,rows);\n'+key)
    p.write_text(full[:a]+s+full[b:])
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(root/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
