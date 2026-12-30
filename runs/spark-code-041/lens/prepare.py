"""Reuse the checked TP2 tiled vocabulary head and the original prompt replay boundary."""
import difflib,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
patch=Path('runs/spark-code-034/joint/trace.patch').read_bytes()
names=[x[6:] for x in patch.decode().splitlines() if x.startswith('+++ b/')]
with tempfile.TemporaryDirectory() as tmp:
 tree=Path(tmp)
 for n in names:
    p=tree/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
 subprocess.run(['git','apply','-'],cwd=tree,input=patch,check=True)
 m='zig/src/families/dsv41/model.zig';p=m.replace('model.zig','prompt.zig')
 def edit(n,a,b):
    file=tree/n;s=file.read_text();assert s.count(a)==1,(n,a);file.write_text(s.replace(a,b))
 key='pub const VerificationHead = struct {'
 edit(p,key,(r/'probe.zig').read_text()+'\n'+key)
 a=(tree/m).read_text()
 start=a.index('        const widths=[_]usize')
 end=a.index('        try m.stream.synchronize();',start)
 edit(m,a[start:end],'''        if(m.dr!=null) return error.LensDrafter;
        const idx=joint_index;
        joint_index+=1;
        const testing=prompt.openLens(idx);
        const tile:usize=16;
''')
 # Remove the unused original route instrumentation.
 a=(tree/m).read_text();start=a.index('                if(idx==10)');end=a.index('                rows += ch.n;',start)
 edit(m,a[start:end],'')
 a=(tree/m).read_text();start=a.index('            if(idx==10)');end=a.index('            if (rows >=',start)
 edit(m,a[start:end],'')
 a=(tree/m).read_text();start=a.index('            var premask:');end=a.index('            var rows:',start)
 edit(m,a[start:end],'')
 key='        const verifier=prompt.VerificationHead{'
 edit(m,key,'        const lens_tmp=try arena.take(total*c.hc*c.hidden*2);\n'+key)
 key='            for (states) |*state| prompt.endLayer(&state.ch);'
 edit(m,key,key+'''
            const depth=li+1;
            if(!testing and (depth==2 or depth==4 or depth==8 or depth==32 or depth==40)){
                for(states,inputs,0..) |*state,input,slot| {
                    const last=std.mem.indexOfScalar(i32,input.seq,128822) orelse return error.LensPrompt;
                    const first=if(idx<4) state.ch.start else last;
                    try prompt.collectLens(e,&state.ch,lens_tmp,verifier,first,idx,slot,depth);
                }
            }''')
 key='            try prompt.verifyHead(e,ch,last-ch.start,tile,verifier);'
 edit(m,key,'            if(testing) try prompt.testLens(e,ch,verifier,idx,i,input.seq.len-last);\n'+key)
 (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
