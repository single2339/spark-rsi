import difflib,json,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
patch=Path('runs/spark-code-034/joint/trace.patch').read_bytes()
names=[line[6:] for line in patch.decode().splitlines() if line.startswith('+++ b/')]
with tempfile.TemporaryDirectory() as tmp:
    tree=Path(tmp)
    for name in names:
        p=tree/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/name).read_bytes())
    subprocess.run(['git','apply','-'],cwd=tree,input=patch,check=True)
    n='zig/src/families/dsv41/model.zig'
    s=(tree/n).read_text()
    def edit(a,b):
        global s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    edit('const widths=[_]usize{1,16,1,16,16,1,16,1,1,16,16,16};','const widths=[_]usize{16,16,16,16,16,16};')
    assert s.count('if(idx==10)')==2
    s=s.replace('if(idx==10)','if(idx%2==0)')
    key='                    for(0..ch.n) |row| {'
    edit(key,r'''                    const first=last_prompt+1-ch.start;
                    if(first>ch.n) return error.BadOffset;
                    const actual=picks[first*7..ch.n*7];
                    var encoded:[18432]u8=undefined;
                    std.debug.print("{{\"prefix_group\":{d},\"layer\":{d},\"request\":{d},\"picks\":\"{s}\"}}\n",
                        .{idx,li,j,std.base64.standard.Encoder.encode(&encoded,std.mem.sliceAsBytes(actual))});
'''+key)
    (tree/n).write_text(s)
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
