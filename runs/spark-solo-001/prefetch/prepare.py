import difflib,hashlib,json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
meta=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())
names=sorted(meta['source_files'])
base={n:(Path('runs/spark-code-038/parent-source')/n).read_text() for n in names}
src={n:(Path('runs/spark-code-001/upstream')/n).read_text() for n in names}
def diff(a,b):
    return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names).encode()
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(diff(src,base))==meta['patch_sha256']
new=base.copy()
n='zig/src/families/dsv41/model.zig'
needle='        const t0 = m.now();\n        try round.forward(e, &m.rd, &m.ch, &m.caches, m.rings'
assert new[n].count(needle)==1
new[n]=new[n].replace(needle,'''        const saved_prefetch = m.rd.pf;
        if (m.graphs == null and absorb.len == 1 and saved_prefetch != null and !m.rd.pf_out) {
            m.rd.pf = null;
            const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
            if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true, .monotonic))
                std.debug.print("rsi solo skip prefetch\\n", .{});
        }
        defer m.rd.pf = saved_prefetch;
'''+needle)
inc=diff(base,new);full=diff(src,new)
(r/'increment.patch').write_bytes(inc);(r/'candidate.patch').write_bytes(full)
write_json(r/'proposal.json',{**meta,'target':'solo-target-prefetch','hypothesis':'Avoid paced weight prefetch launches on the eager target when a single request is verified and the previous prefetch is complete.','parent_sha256':meta['patch_sha256'],'child_sha256':sha(inc),'patch_sha256':sha(full)})
