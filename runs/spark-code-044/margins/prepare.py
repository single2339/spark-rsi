from pathlib import Path
import difflib,json,subprocess,tempfile
r=Path(__file__).parent;up=Path('runs/spark-code-001/upstream')
patch=Path('runs/spark-code-042/sparse/trace.patch').read_bytes()
files=[s[6:] for s in patch.decode().splitlines() if s.startswith('+++ b/')]
schedule=[0,1,3,4,0,5,0,1,3,4,5,3,5,1,0,4,4,0,5,3,1]
(r/'schedule.json').write_text(json.dumps(schedule))
with tempfile.TemporaryDirectory() as tmp:
    tree=Path(tmp)
    for n in files:
        p=tree/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],cwd=tree,input=patch,check=True)
    ex='zig/src/families/dsv41/exl3_experts.zig'
    subprocess.run(['git','apply','--include='+ex,'-'],cwd=tree,input=(r.parent/'service/increment.patch').read_bytes(),check=True)
    p=tree/ex;s=p.read_text()
    s=s.replace('fn reserveSharedWindow','pub var use_window=false;\nfn reserveSharedWindow').replace('r,limit,k.window_capacity);','r,limit,if(use_window) k.window_capacity else 0);')
    assert 'if(use_window)' in s;p.write_text(s)
    p=tree/'zig/src/families/dsv41/model.zig';s=p.read_text()
    s=s.replace('const keep=([_]usize{6,4,4,2,0})[arms[idx]];', 'exl3_experts.use_window=arms[idx]==5;\n        const keep=([_]usize{6,4,4,2,0,6})[arms[idx]];')
    arms=next(l for l in s.splitlines() if 'const arms=[_]usize{' in l)
    s=s.replace(arms,'        const arms=[_]usize{'+','.join(map(str,schedule))+'};')
    a='        const tile:usize=16;';assert s.count(a)==1
    s=s.replace(a,a+'''
        const State=struct {var input_digest:[32]u8=undefined;};
        var digest=std.crypto.hash.sha2.Sha256.init(.{});
        for(inputs) |q| {
            const len=q.seq.len;digest.update(std.mem.asBytes(&len));digest.update(std.mem.sliceAsBytes(q.seq));
        }
        const value=digest.finalResult();
        if(idx==0) State.input_digest=value else if(!std.mem.eql(u8,&value,&State.input_digest)) return error.WrongMarginInput;''')
    a='prompt.verifyHead(e,ch,last-ch.start,tile,verifier);';assert s.count(a)==1
    p.write_text(s.replace(a,'prompt.verifyHead(e,ch,last-ch.start,tile,verifier,idx,i);'))
    p=tree/'zig/src/families/dsv41/prompt.zig';s=p.read_text()
    a='pub fn verifyHead(';assert s.count(a)==1
    s=s.replace(a,(r/'audit.zig').read_text()+'\n'+a).replace('tile: usize, ws: VerificationHead) !void','tile: usize, ws: VerificationHead, group:usize, request:usize) !void')
    a='        try e.ops.argmaxRows(e.s, ws.row_order, vocab, vocab, rows, ws.ids + (off-first)*4);';assert s.count(a)==1
    p.write_text(s.replace(a,'        if(group<6) try auditMargins(e,ws.row_order,request,off-first,rows,ch.n-first,vocab,group);\n'+a))
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in files))
