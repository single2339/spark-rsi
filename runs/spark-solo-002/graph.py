"""Use the verifier's CUDA graphs for one stream, independently of drafter graphs."""
import difflib,hashlib,json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
dest=r/'TARGET_GRAPH';dest.mkdir(exist_ok=True)
meta=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())
names=sorted(meta['source_files'])
p=Path('runs/spark-code-038/parent-source');u=Path('runs/spark-code-001/upstream')
src={n:(p/n).read_text() for n in names}
def diff(base):return ''.join(''.join(difflib.unified_diff((base/n).read_text().splitlines(True),src[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names).encode()
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(diff(u))==meta['patch_sha256']
n='zig/src/families/dsv41/model.zig'
def edit(a,b):
    assert src[n].count(a)==1,a
    src[n]=src[n].replace(a,b)
edit('    graphs: ?round.Graphs = null,','    solo_graphs: bool = false,\n    graphs: ?round.Graphs = null,')
edit('        if (o.graphs) m.graphs = round.Graphs.init(gpa);','        m.solo_graphs = !o.graphs and m.world == 2 and m.eng.c.hidden == 5120 and m.eng.two == null;\n        if (o.graphs or m.solo_graphs) m.graphs = round.Graphs.init(gpa);')
a='        try round.forward(e, &m.rd'
edit(a,'''        const use_graph = !m.solo_graphs or absorb.len == 1;
'''+a)
edit('if (m.graphs) |*g| g else null);','if (use_graph and m.graphs != null) &m.graphs.? else null);\n        if (m.solo_graphs and use_graph and m.graphs.?.map.count() != 0) {\n            const Notice = struct { var seen = std.atomic.Value(bool).init(false); };\n            if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic))\n                std.debug.print("rsi solo TARGET_GRAPH cached {d}\\n", .{m.graphs.?.map.count()});\n        }')
(dest/'increment.patch').write_bytes(diff(p))
patch=diff(u);(dest/'candidate.patch').write_bytes(patch)
write_json(dest/'proposal.json',{**meta,'target':'TARGET_GRAPH','parent_sha256':meta['patch_sha256'],'patch_sha256':sha(patch)})
