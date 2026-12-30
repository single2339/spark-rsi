"""Also retain the actual requested draft prefixes to score causal proposals later."""
from pathlib import Path
import difflib,tempfile,subprocess
r=Path(__file__).parent
f='zig/src/families/dsv41/lanes.zig'
patch=(r/'trace.patch').read_bytes()
orig=(Path('runs/spark-code-001/upstream')/f).read_bytes()
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/f
    p.parent.mkdir(parents=True);p.write_bytes(orig)
    subprocess.run(['/usr/bin/git','apply','--include='+f,'-'],input=patch,cwd=tmp,check=True)
    s=p.read_text()
anchor='            l.nheld = k;'
assert s.count(anchor)==1
s=s.replace(anchor,anchor+'''
            std.debug.print("{{\\"draft_slot\\":{d},\\"q0\\":{d},\\"id\\":{d},\\"draft\\":[", .{slots[i], q0[i], tokens[i]});
            for (l.held[0..k], 0..) |tok, j| {
                if (j != 0) std.debug.print(",", .{});
                std.debug.print("{d}", .{tok});
            }
            std.debug.print("]}}\\n", .{});
''')
start=patch.index(('--- a/'+f+'\n').encode())
end=patch.index(b'\n--- a/',start)+1
delta=b''.join(difflib.diff_bytes(difflib.unified_diff,orig.splitlines(True),s.encode().splitlines(True),fromfile=('a/'+f).encode(),tofile=('b/'+f).encode()))
(r/'trace.patch').write_bytes(patch[:start]+delta+patch[end:])
