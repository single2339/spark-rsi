import difflib,json
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
src=Path('runs/spark-code-038/parent-source')
files=list(json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())['source_files'])
e='zig/src/families/dsv41/exl3_experts.zig'
rd='zig/src/families/dsv41/round.zig'
states={n:(src/n).read_text() for n in files}
states[rd]=(up/rd).read_text()
key='pub const RoutedRows ='
assert states[e].count(key)==1
states[e]=states[e].replace(key,(r/'probe.zig').read_text()+'\n'+key)
key='    } else try exl3_experts.decode(e.ex, e.s, lay.experts, ch.xsd, rd.x, c.hidden, rd.pick, rd.mw, rd.pm, R, c.swiglu_limit);'
assert states[rd].count(key)==1
states[rd]=states[rd].replace(key,key+'\n    if (e.two==null) try exl3_experts.checkSlot(e.ex,e.s,lay.experts,ch.xsd,rd.x,rd.pick,rd.mw,rd.pm,R,c.swiglu_limit,li);')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),v.splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n,v in states.items()))
