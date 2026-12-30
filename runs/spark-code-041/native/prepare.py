"""Apply the same router conversion change to the frozen 035 whole-batch timer."""
import difflib,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent;up=Path('runs/spark-code-001/upstream');base=Path('runs/spark-code-039/phases')
phase=(base/'trace.patch').read_bytes()
names=[l[6:] for l in phase.decode().splitlines() if l.startswith('+++ b/')]
p='zig/src/families/dsv41/prompt.zig';m=p.replace('prompt.zig','model.zig')
with tempfile.TemporaryDirectory() as tmp:
 tree=Path(tmp)
 for n in names:
    f=tree/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes((up/n).read_bytes())
 subprocess.run(['git','apply','-'],input=phase,cwd=tree,check=True)
 subprocess.run(['git','apply','-'],input=(r.parent/'service/increment.patch').read_bytes(),cwd=tree,check=True)
 def edit(n,a,b):
    f=tree/n;s=f.read_text();assert s.count(a)==1,(n,a);f.write_text(s.replace(a,b))
 key='pub fn routeMoeCached('
 edit(p,key,'pub var conversions:usize=0;\npub var reuse_hits:usize=0;\n\n'+key)
 edit(p,'        if (!ready.*) {','        if (!ready.*) {\n            conversions+=1;')
 edit(p,'            const Notice = struct { var seen = false; };\n            if (!Notice.seen) { std.debug.print("rsi reusing','            reuse_hits+=1;\n            const Notice = struct { var seen = false; };\n            if (!Notice.seen) { std.debug.print("rsi reusing')
 key=next(l for l in (tree/m).read_text().splitlines() if l.startswith('    pub fn fillGroup('))
 edit(m,key,'    var conversion_batch:usize=0;\n'+key+'''
        if(inputs.len!=4) return error.WrongCohort;
        const arms=[_]bool{false,true,false,true,true,false,true,false,false,true};
        const idx=conversion_batch;
        conversion_batch+=1;
        const reuse=arms[idx%10];
        prompt.conversions=0;prompt.reuse_hits=0;
        defer std.debug.print("{{\\"conversion_group\\":{d},\\"arm\\":{d},\\"conversions\\":{d},\\"skips\\":{d}}}\\n",.{idx,@intFromBool(reuse),prompt.conversions,prompt.reuse_hits});''')
 key='                try prompt.routeMoeCached(e, ch, li, &gate_ready);'
 edit(m,key,'                if (!reuse) gate_ready=false;\n'+key)
 (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
(r/'gate.cu').write_bytes((base/'gate.cu').read_bytes())
