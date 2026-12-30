import difflib,json,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent;up=Path('runs/spark-code-001/upstream')
patch=Path('runs/spark-code-039/phases/trace.patch').read_bytes()
files=[l[6:] for l in patch.decode().splitlines() if l.startswith('+++ b/')]
schedule=[2,0,1,2,3,0,1,3,2,1,2,0,3,2,3,1,0,3,0,2,1]
(r/'schedule.json').write_text(json.dumps(schedule))
with tempfile.TemporaryDirectory() as td:
    tree=Path(td)
    for name in files:
        p=tree/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/name).read_bytes())
    subprocess.run(['git','apply','-'],cwd=tree,input=patch,check=True)
    ex='zig/src/families/dsv41/exl3_experts.zig';m=ex.replace('exl3_experts','model')
    def sub(s,a,b):
        assert s.count(a)==1,a
        return s.replace(a,b)
    p=tree/m;s=p.read_text();line=next(l for l in s.splitlines() if l.startswith('    pub fn fillGroup('))
    s=sub(s,line,line+'''
        if(inputs.len!=4) return error.RequiresFourPrompts;
        const State=struct {var group:usize=0;var digest:[32]u8=undefined;};
        const arms=[_]usize{SCHEDULE};
        if(State.group>=arms.len) return error.WrongGroup;
        var h=std.crypto.hash.sha2.Sha256.init(.{});
        for(inputs) |q| {
            const n=q.seq.len;h.update(std.mem.asBytes(&n));h.update(std.mem.sliceAsBytes(q.seq));
        }
        const digest=h.finalResult();
        if(State.group==0) State.digest=digest else if(!std.mem.eql(u8,&digest,&State.digest)) return error.WrongPrompt;
        exl3_experts.tile_arm=arms[State.group];
        exl3_experts.tile_layer=0;
        exl3_experts.tile_capture=State.group==0;
        std.debug.print("{{\\"tile_group\\":{d},\\"arm\\":{d}}}\\n",.{State.group,exl3_experts.tile_arm});
        defer std.debug.print("{{\\"sized_layers\\":{d}}}\\n",.{exl3_experts.tile_layer});
        State.group+=1;'''.replace('SCHEDULE',','.join(map(str,schedule))))
    batch=next(l for l in s.splitlines() if 'try exl3_experts.promptBatch' in l)
    s=sub(s,batch,'                exl3_experts.tile_in_group=true;\n                defer exl3_experts.tile_in_group=false;\n'+batch)
    p.write_text(s)
    p=tree/ex;s=p.read_text()
    decl=next(l for l in s.splitlines() if l.startswith('pub fn prompt('))
    s=sub(s,decl,'''pub var tile_in_group:bool=false;
pub var tile_arm:usize=0;
pub var tile_layer:usize=0;
pub var tile_capture:bool=false;
var gu_sizes:[40]usize=undefined;
var down_sizes:[40]usize=undefined;
var recorded_rows:[40]usize=undefined;
'''+decl)
    s=sub(s,'    const n_gu = listLen','    var n_gu = listLen')
    s=sub(s,'    const n_d = listLen','    var n_d = listLen')
    key=next(l for l in s.splitlines() if 'try launch(k.group_count' in l)
    measure=(r.parent/'size.zig').read_text().split('        n_gu=gu;')[0]
    s=sub(s,key,key+'''
    if(tile_in_group) {
    if(e!=385 or slots!=7 or tile_layer>=40) return error.BadMeasureShape;
    const li=tile_layer;tile_layer+=1;
    if(tile_capture) recorded_rows[li]=r else if(r!=recorded_rows[li]) return error.WrongRowCount;
    if(tile_arm==1 or tile_arm==2) {
'''+measure+'''
        if(tile_capture) {
            gu_sizes[li]=gu;down_sizes[li]=dn;
            std.debug.print("{{\\"tile_layer\\":{d},\\"rows\\":{d},\\"gate_full\\":{d},\\"gate_live\\":{d},\\"down_full\\":{d},\\"down_live\\":{d}}}\\n",.{li,r,n_gu,gu,n_d,dn});
        } else if(gu!=gu_sizes[li] or dn!=down_sizes[li]) return error.TilesChanged;
    }
    if(tile_arm==2 or tile_arm==3) {
        n_gu=gu_sizes[li];n_d=down_sizes[li];
    }
    }''')
    p.write_text(s)
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in files))
