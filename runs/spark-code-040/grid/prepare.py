import difflib,json,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
base=Path('runs/spark-code-039/phases')
patch=(base/'trace.patch').read_bytes()
names=[x[6:] for x in patch.decode().splitlines() if x.startswith('+++ b/')]
with tempfile.TemporaryDirectory() as tmp:
 tree=Path(tmp)
 for n in names:
    f=tree/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes((up/n).read_bytes())
 subprocess.run(['git','apply','-'],cwd=tree,input=patch,check=True)
 m='zig/src/families/dsv41/model.zig';ex=m.replace('model.zig','exl3_experts.zig')
 def edit(n,anchor,replacement):
    p=tree/n;s=p.read_text();assert s.count(anchor)==1,anchor;p.write_text(s.replace(anchor,replacement))
 edit(m,'    graph_seq: u64 = 0,','    grid_batch: usize = 0,\n    grid_arm: bool = false,\n    graph_seq: u64 = 0,')
 key='        try m.phaseMark(2);'
 # Both fillChunk and fillGroup have this marker. Restrict scheduling to group entry.
 line=next(x for x in (tree/m).read_text().splitlines() if x.startswith('    pub fn fillGroup('))
 edit(m,line,line+'''
        if (inputs.len!=4) return error.UnexpectedGridGroup;
        const arms=[_]bool{false,true,false,true,true,false,true,false,false,true};
        m.grid_arm=arms[m.grid_batch%arms.len];
        std.debug.print("{{\\"rsi_grid_group\\":{d},\\"arm\\":{d}}}\\n",.{m.grid_batch,@intFromBool(m.grid_arm)});
        m.grid_batch+=1;''')
 key='        try m.phaseMark(4);'
 edit(m,key,key+'''
        exl3_experts.tight_target_grid=m.grid_arm;
        exl3_experts.grid_seen=0;
        defer std.debug.print("{{\\\"rsi_grid_verify\\\":{d},\\\"places\\\":{d}}}\\n",.{m.grid_batch-1,exl3_experts.grid_seen});
        defer exl3_experts.tight_target_grid=false;''')
 key='pub fn decodeLaunches('
 edit(ex,key,'pub var tight_target_grid: bool = false;\npub var grid_seen: usize = 0;\n\n'+key)
 key="const maxu = @min(p, e); // the window's expert places"
 edit(ex,key,"const maxu = if (tight_target_grid and slots==7 and e==385 and d==5120 and i==1152) @min(r*6+1,e) else @min(p,e); // the window's expert places")
 a='    const mt = (r + 15) / 16; // a place'
 edit(ex,a,'    grid_seen+=maxu;\n'+a)
 (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
(r/'gate.cu').write_bytes((base/'gate.cu').read_bytes())
