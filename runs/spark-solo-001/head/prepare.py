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
n='zig/src/families/dsv41/draft.zig'
start=new[n].index('        // the head on every row')
end=new[n].index('        try Probe.check(probe, .local',start)
part=new[n][start:end].replace('dr.xc, R, d','dr.xc, head_rows, d').replace('c.eps, R, d','c.eps, head_rows, d').replace('prompt.grouped(e, ch, R,','prompt.grouped(e, ch, head_rows,')
part=part[part.index('\n')+1:]
new[n]=new[n][:start]+'''        // A single stream only reads the first steps rows of its vocabulary scores.
        // Preserve full diagnostic tensors and segmented layouts with a full-block stride.
        const head_rows = if (N == 1 and probe == null and dr.mk.segs == 1) steps else R;
        if (head_rows < R) {
            const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
            if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true, .monotonic))
                std.debug.print("rsi solo vocabulary rows {d}/{d}\\n", .{head_rows,R});
        }
'''+part+new[n][end:]
inc=diff(base,new);full=diff(src,new)
(r/'increment.patch').write_bytes(inc);(r/'candidate.patch').write_bytes(full)
write_json(r/'proposal.json',{**meta,'target':'solo-draft-head','hypothesis':'Compute the consumed prefix of DSpark vocabulary rows when there is one stream and one contiguous segment.','parent_sha256':meta['patch_sha256'],'child_sha256':sha(inc),'patch_sha256':sha(full)})
