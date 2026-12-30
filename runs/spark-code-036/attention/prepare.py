"""Attribute the attention interval using events on TensorFold's actual execution stream."""
from pathlib import Path
import json, tempfile, difflib, subprocess

r=Path(__file__).parent
base=Path('runs/spark-code-035/phases/trace.patch')
up=Path('runs/spark-code-001/upstream')
names=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())['source_files']
def rep(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
with tempfile.TemporaryDirectory() as tmp:
    tree=Path(tmp)
    for name in names:
        p=tree/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes((up/name).read_bytes())
    subprocess.run(['git','apply','-'],cwd=tree,input=base.read_bytes(),check=True)
    f=tree/'zig/src/families/dsv41'
    p=f/'model.zig';src=p.read_text()
    anchor='        const per_layer=inputs.len*7+2;'
    src=rep(src,anchor,anchor+'''
        const detail=try m.gpa.alloc([10]cuda.Event,if(measured) c.layers*inputs.len else 0);
        var detail_made:usize=0;
        defer {
            prompt.detail_marks=null;
            for(0..detail_made) |v| detail[v/10][v%10].deinit();
            m.gpa.free(detail);
        }
        for(detail) |*row| for(row) |*event| {
            event.*=try cuda.Event.init(e.d,true);
            detail_made+=1;
        };''')
    line=next(l for l in src.splitlines() if l.startswith('                try prompt.attention(e, ch, &state.view'))
    src=rep(src,line,'                if(measured) prompt.detail_marks=&detail[li*inputs.len+j];\n'+line+'\n                prompt.detail_marks=null;')
    anchor='                var ms:[9]f32=@splat(0);'
    src=rep(src,anchor,r'''                var parts:[9]f32=@splat(0);
                for(detail[li*inputs.len..][0..inputs.len]) |row| {
                    for(0..9) |k| parts[k]+=try cuda.Event.elapsedMs(row[k],row[k+1]);
                }
                std.debug.print("{{\"detail_group\":{d},\"layer\":{d},\"ms\":[",.{idx,li});
                for(parts,0..) |v,k| std.debug.print("{s}{d:.6}",.{if(k==0) "" else ",",v});
                std.debug.print("]}}\n",.{});
'''+anchor)
    p.write_text(src)
    p=f/'prompt.zig';s=p.read_text();i=s.index('pub fn attention(');j=s.index('\n}',i)
    t=s[i:j]
    def mark(k):return f'    if (detail_marks) |marks| try marks[{k}].record(e.s);'
    for k,anchor in [(0,'    if (n > 128) {\n        try mm(e, ch, lay.wq_a'),(1,'    try tri_basic.rmsnorm('),
                     (2,'    try tri_norm.ropeHeads(e.t, ch.q,'),(3,'    var comp: tri_attn.Comp'),
                     (5,'    try tri_attn.sparseAttn('),(6,'    try tri_norm.ropeHeads(e.t, ch.o,'),(7,'    const groups = lay.groups;'),
                     (8,'    if (e.two) |t| return t.woB')]:
        t=rep(t,anchor,mark(k)+'\n'+anchor)
    old='        if (lay.comp_wkv != null and !kv_done) try kvSourceUpdate(e, ch, cs, sh, li);'
    t=rep(t,old,'')
    t=rep(t,'    var comp: tri_attn.Comp','    if(lay.ratio!=0 and lay.comp_wkv!=null and !kv_done) try kvSourceUpdate(e,ch,cs,sh,li);\n'+mark(4)+'\n    var comp: tri_attn.Comp')+ '\n'+mark(9)
    p.write_text(s[:i]+'pub var detail_marks:?*[10]cuda.Event=null;\n'+t+s[j:])
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
