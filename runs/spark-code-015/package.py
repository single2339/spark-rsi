from pathlib import Path
import json,hashlib,difflib,subprocess
r=Path(__file__).parent
base=Path('runs/spark-code-014/service');u=Path('runs/spark-code-001/upstream')
def read(p):return json.loads(p.read_text())
v=read(r/'proposal.json');m=read(base/'proposal.json');f='zig/src/families/dsv41/lanes.zig'
sha=lambda b:hashlib.sha256(b).hexdigest()
b=(base/'candidate.patch').read_bytes();assert sha(b)==m['patch_sha256']
src=r/'source'
for name,h in m['source_files'].items():
    old=(u/name).read_bytes();assert sha(old)==h
    p=src/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(old)
subprocess.run(['/usr/bin/git','apply','-'],cwd=src,input=b,check=True)
p=src/f;before=p.read_text()
def rep(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
s=rep(before,'    nheld: usize = 0,', '''    nheld: usize = 0,
    wide_misses: u8 = 0,
    short_passes: u8 = 0,
    reported_cap: bool = false,''')
s=rep(s,'            .draft = draftFn,','            .draft = draftFn,\n            .tree = actualHeldFn,')
s=rep(s,'    /// One drafter pass for every stream asked:', '''    // The planner reads the actual held count after a request-local depth cap.
    fn actualHeldFn(ptr: *anyopaque, stream: *lanes.Stream, _: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const self = of(ptr);
        if (!adaptive(self.m)) return null;
        const lane = self.streams.getPtr(stream) orelse return error.UnknownStream;
        return .{ .count = @intCast(lane.nheld) };
    }

    fn adaptive(m: *const Model) bool {
        return m.world == 2 and m.pgraphs == null and m.eng.c.hidden == 5120 and
            m.eng.round_rows == 20 and m.dr != null and m.dr.?.n == 8;
    }

    /// One drafter pass for every stream asked:''')
s=rep(s,'            @memcpy(o.drafts[0..w.held], l.held[0..w.held]);','''            if (adaptive(m) and greedy and w.held >= 6 and w.parents == null and w.tokens.len == 0 and w.stream.gate == null) {
                if (std.mem.eql(u32, l.held[0..6], o.sampled[0..6])) {
                    l.wide_misses = 0;
                } else {
                    l.wide_misses += 1;
                    if (l.wide_misses >= MISSES) {
                        l.short_passes = COOLDOWN;
                        l.wide_misses = 0;
                    }
                }
            }
            @memcpy(o.drafts[0..w.held], l.held[0..w.held]);'''.replace('MISSES',str(v['misses'])).replace('COOLDOWN',str(v['cooldown'])))
s=rep(s,'            depths[n] = @min(r.depth, block);','''            depths[n] = @min(r.depth, block);
            if (depths[n] > 5 and l.short_passes > 0) {
                depths[n] = 5;
                l.short_passes -= 1;
                if (!l.reported_cap) {
                    std.debug.print("rsi per-stream cap requested={d} granted=5 slot={d}\\n", .{r.depth, l.slot});
                    l.reported_cap = true;
                }
            }''')
dest=r/'edit';dest.mkdir(exist_ok=True)
delta=''.join(difflib.unified_diff(before.splitlines(True),s.splitlines(True),fromfile='a/'+f,tofile='b/'+f)).encode()
(dest/'candidate.patch').write_bytes(delta)
(dest/'proposal.json').write_text(json.dumps(dict(phase='adaptive-draft-depth',hypothesis=v['hypothesis'],file=f,source_sha256=sha(before.encode())),indent=2))
from spark_rsi.engine_code import compose_patch
compose_patch(base,dest,u,r/'service')
