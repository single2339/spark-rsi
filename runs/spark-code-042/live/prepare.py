import difflib,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
patch=(r.parent/'sparse/trace.patch').read_bytes()
names=[line[6:] for line in patch.decode().splitlines() if line.startswith('+++ b/')]
with tempfile.TemporaryDirectory() as td:
    tree=Path(td)
    for n in names:
        p=tree/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],cwd=tree,input=patch,check=True)
    p=tree/'zig/src/families/dsv41/model.zig'
    s=p.read_text()
    line=next(l for l in s.splitlines() if 'pub fn fillGroup(m:' in l)
    s=s.replace(line,(r/'block.zig').read_text()+'\n'+line.replace('pub fn fillGroup','fn livePass').replace('logits: ?[]f32)','logits: ?[]f32, arm:usize)'))
    a=s.index('        const arms=[_]usize')
    b=s.index('        const idx=joint_index;',a)
    s=s[:a]+'        if(m.dr!=null or arm>1) return error.LiveMode;\n'+s[b:]
    s=s.replace('arms[idx]','arm')
    k='            var buf:[3440]u8=undefined;'
    assert s.count(k)==1
    s=s.replace(k,'            if(n>160) return error.LiveLimit;\n            @memcpy(observed[i][0..n],predicted[0..n]);\n'+k)
    p.write_text(s)
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
