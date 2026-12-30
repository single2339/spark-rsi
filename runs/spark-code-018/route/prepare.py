from pathlib import Path
import json,difflib
r=Path(__file__).parent;u=Path('runs/spark-code-001/upstream');p=Path('runs/spark-code-009/parent-src')
m=json.loads(Path('domains/spark/patches/grouped-prefill-coalesce/proposal.json').read_text())
src={f:(p/f).read_text() for f in m['source_files']}
def rep(f,a,b):
 assert src[f].count(a)==1
 src[f]=src[f].replace(a,b)
e='zig/src/families/dsv41/exl3_experts.zig';mod='zig/src/families/dsv41/model.zig'
rep(e,'pub const RoutedRows =',(r/'route.zig').read_text()+'\npub const RoutedRows =')
needle='    // gate and up: grid (1, N / 64'
rep(e,needle,'    try gateTraffic(s, ex, pick, r, slots);\n'+needle)
rep(mod,'                try exl3_experts.promptBatch','                exl3_experts.trace_layer = li;\n                try exl3_experts.promptBatch')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((u/f).read_text().splitlines(True),s.splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f,s in src.items()))
