import difflib, json, subprocess, tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
patch=Path('runs/spark-code-034/joint/trace.patch').read_bytes()
files=[l[6:] for l in patch.decode().splitlines() if l.startswith('+++ b/')]
m='zig/src/families/dsv41/model.zig'
schedule=json.loads((r/'schedule.json').read_text())
with tempfile.TemporaryDirectory() as td:
    tree=Path(td)
    for n in files:
        p=tree/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],cwd=tree,input=patch,check=True)
    s=(tree/m).read_text()
    def sub(a,b):
        global s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('const widths=[_]usize{1,16,1,16,16,1,16,1,1,16,16,16};', 'const arms=[_]usize{'+','.join(str(t['arm']) for t in schedule)+'};')
    sub('joint_index >= widths.len','joint_index >= arms.len')
    sub('const tile=widths[idx];','''const tile:usize=16;
        const keep=([_]usize{6,4,4,2,0})[arms[idx]];
        const normalize=arms[idx]==2 or arms[idx]==3;
        const Image=struct {const binary align(8)=@embedFile("read.cubin").*;};
        var module=try cuda.Module.load(e.d,&Image.binary);
        defer module.unload();
        const compact=try module.function("compact_routes");''')
    sub('const states = try m.gpa.alloc(Group, inputs.len);','''const selected_p=try arena.take(total*7*4);
        const selected_w=try arena.take(total*7*4);
        var scratch=m.ch.xs;
        scratch.slots=keep+1;
        const states = try m.gpa.alloc(Group, inputs.len);''')
    start=s.index('                if(idx==10) {')
    end=s.index('                rows += ch.n;',start)
    s=s[:start]+'''                if(keep<6) {
                    const p=selected_p+rows*(keep+1)*4;
                    const w=selected_w+rows*(keep+1)*4;
                    var a:cuda.Args=.{};
                    a.add(ch.pick);a.add(ch.wts);a.add(p);a.add(w);
                    a.add(@as(i32,@intCast(ch.n)));a.add(@as(i32,@intCast(keep)));a.add(@as(i32,@intFromBool(normalize)));
                    try cuda.launch.launch(compact,.{.grid=.{.x=@intCast((ch.n+63)/64)},.block=.{.x=64}},e.s,&a);
                    routed[j].pick=p;routed[j].wts=w;
                }
'''+s[end:]
    s=s[:s.index('            if(idx==10) {')]+s[s.index('            if (rows >= exl3_experts.exact_rows) {',s.index('            if(idx==10) {')):]
    sub('            var premask:[49]u8=@splat(0);\n            var futmask:[49]u8=@splat(0);\n','')
    sub('li].experts, m.ch.xs, ws, routed','li].experts, scratch, ws, routed')
    sub('for (states) |*state| try prompt.applyMoe(e, &state.ch, li);','return error.UnexpectedSmallBatch;')
    (tree/m).write_text(s)
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in files))
