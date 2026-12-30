import difflib,json
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
src=r.parent/'parent-source'
names=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())['source_files']
s={n:(src/n).read_text() for n in names}
e='zig/src/families/dsv41/exl3_experts.zig'
m='zig/src/families/dsv41/model.zig'
k='pub const RoutedRows ='
assert s[e].count(k)==1
s[e]=s[e].replace(k,(r/'probe.zig').read_text()+'\n'+k)
k='                try exl3_experts.promptBatch(e.ex, e.s, e.w.layers[li].experts, m.ch.xs, ws, routed[0..inputs.len], c.swiglu_limit);'
assert s[m].count(k)==1
s[m]=s[m].replace(k,'                if (inputs.len==4 and e.slots()==7) try exl3_experts.cohortRoutes(e.s,e.w.layers[li].experts,routed[0..4],li);\n'+k)
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),v.splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n,v in s.items()))
