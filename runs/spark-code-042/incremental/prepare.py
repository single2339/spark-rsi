import difflib,json,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
p=Path('runs/spark-code-038/parent-source')
prefix='zig/src/families/dsv41/'
allnames=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())['source_files']
src={n:(p/n).read_text() for n in allnames}
# Use the existing four-FIFO-request timing harness; all active lanes finish before a mode switch.
main=prefix+'lanes_main.zig'
with tempfile.TemporaryDirectory() as td:
    tree=Path(td);dest=tree/main;dest.parent.mkdir(parents=True);dest.write_bytes((up/main).read_bytes())
    subprocess.run(['git','apply','--include='+main,'-'],cwd=tree,input=Path('runs/spark-code-034/joint/trace.patch').read_bytes(),check=True)
    src[main]=dest.read_text()
rd=prefix+'round.zig';src[rd]=(up/rd).read_text()
def repl(n,key,new):
    assert src[n].count(key)==1,(n,key)
    src[n]=src[n].replace(key,new)
e=prefix+'exl3_experts.zig'
repl(e,'pub const RoutedRows =',(r/'compact.zig').read_text()+'\npub const RoutedRows =')
m=prefix+'model.zig';pr=prefix+'prompt.zig'
line=next(l for l in src[m].splitlines() if l.startswith('    pub fn fillGroup('))
repl(m,line,line+'\n        exl3_experts.ThinRoute.next();')
repl(m,'li].experts, m.ch.xs, ws, routed','li].experts, exl3_experts.ThinRoute.sized(m.ch.xs), ws, routed')
a=src[pr].index('pub fn routeMoe(');b=src[pr].index('\n}',a)
src[pr]=src[pr][:b]+'\n    try exl3_experts.ThinRoute.pack(e.s,ch.pick,ch.wts,n,true);'+src[pr][b:]
a=src[pr].index('pub fn applyMoe(');b=src[pr].index('\n}',a)
s=src[pr][a:b].replace('ch.xsd, ch.x','exl3_experts.ThinRoute.sized(ch.xsd), ch.x').replace('ch.xs, ch.x','exl3_experts.ThinRoute.sized(ch.xs), ch.x')
src[pr]=src[pr][:a]+s+src[pr][b:]
key='    } else try exl3_experts.decode(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit);'
repl(rd,key,'''    } else {
        try exl3_experts.ThinRoute.pack(e.s,rd.pick,rd.mw,R,false);
        try exl3_experts.decode(e.ex,e.s,lay.experts,exl3_experts.ThinRoute.sized(ch.xsd),rd.x,c.hidden,rd.pick,rd.mw,rd.pm,R,c.swiglu_limit);
    }''')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),s.splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n,s in src.items()))
