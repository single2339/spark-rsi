from pathlib import Path
import difflib,subprocess,json,hashlib
r=Path(__file__).parent;u=Path('runs/spark-code-001/upstream');root=r/'source'
parent=Path('domains/spark/patches/grouped-prefill-coalesce')
meta=json.loads((parent/'proposal.json').read_text());family='zig/src/families/dsv41/lanes.zig'
backend='zig/src/core/lanes/backend.zig';wrapper='zig/src/native/cuda.zig';win='zig/src/core/lanes/windows.zig'
paths=sorted(set(meta['source_files'])|{win})
for f in paths:
 p=root/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((u/f).read_bytes())
subprocess.run(['/usr/bin/git','apply','-'],cwd=root,input=(parent/'candidate.patch').read_bytes(),check=True)
def replace(f,key,value):
 p=root/f;s=p.read_text();assert s.count(key)==1,key;p.write_text(s.replace(key,value))
key='        prefill_group:'
replace(backend,key,'        extend_draft: ?*const fn (*anyopaque, *const Stream, usize, []u32) usize = null,\n'+key)
key='            .prefill_group = if'
replace(wrapper,key,'''            .extend_draft = if (v.extend_draft != null) struct {
                fn f(p: *anyopaque, s: *const lanes.Stream, held: usize, out: []u32) usize {
                    const x = bind(p);
                    return x.inner.vtable.extend_draft.?(x.inner.ptr, s, held, out);
                }
            }.f else null,
'''+key)
key='    if (e.cfg.fill_lanes > 0 and s.drafts'
replace(win,key,'''    if (p.kind == .head and p.held > 0 and p.parents == null and p.lanes == null and s.gate == null) {
        if (e.backend.vtable.extend_draft) |extend| {
            var candidate: [12]u32 = undefined;
            const cap: usize = @intCast(@max(0, @min(@as(i64, candidate.len), s.draftRoom() - 1, @as(i64, e.cfg.batch_rows) - 1)));
            if (cap > p.held) {
                const n = extend(e.backend.ptr, s, p.held, candidate[0..cap]);
                if (n > p.held and n <= cap) {
                    p.kind = .copy;
                    p.held = 0;
                    p.tokens = try a.dupe(u32, candidate[0..n]);
                }
            }
        }
    }
'''+key)
key='            .prefill_group = prefillGroupFn,'
replace(family,key,'            .extend_draft = extendDraftFn,\n'+key)
key='    fn probabilitiesFn('
replace(family,key,'''    fn spanEnabled(m: *const Model) bool {
        return m.world == 2 and m.eng.c.hidden == 5120 and m.pgraphs == null and m.eng.round_rows == 16;
    }

    fn extendDraftFn(ptr: *anyopaque, s: *const lanes.Stream, count: usize, out: []u32) usize {
        const self = of(ptr);
        if (!spanEnabled(self.m) or count == 0 or s.context.items.len < 3) return 0;
        const lane = self.streams.getPtr(s) orelse return 0;
        if (count > lane.nheld or count >= out.len) return 0;
        const history = s.context.items[s.context.items.len -| 4096 ..];
        const n = extendSpan(history, lane.held[0..count], out);
        return n;
    }

    fn extendSpan(history: []const u32, draft_ids: []const u32, out: []u32) usize {
        _ = history;
        _ = draft_ids;
        _ = out;
        return 0;
    }

'''+key)
key='            if (rows > window_rows) return error.WindowTooWide;'
replace(family,key,'''            if (rows > window_rows) {
                if (!(spanEnabled(m) and w.held == 0 and rows <= 13 and rows <= m.eng.round_rows)) return error.WindowTooWide;
                std.debug.print("{{\\"span_verify_rows\\":{d}}}\\n", .{rows});
            }''')
out=r/'scaffold';out.mkdir(exist_ok=True);changes={};parts=[]
for f in paths:
 b=(u/f).read_bytes();n=(root/f).read_bytes()
 if n==b:continue
 changes[f]=hashlib.sha256(b).hexdigest()
 parts.extend(difflib.diff_bytes(difflib.unified_diff,b.splitlines(True),n.splitlines(True),fromfile=('a/'+f).encode(),tofile=('b/'+f).encode()))
patch=b''.join(parts);(out/'candidate.patch').write_bytes(patch);(out/'proposal.json').write_text(json.dumps({**meta,'source_files':changes,'patch_sha256':hashlib.sha256(patch).hexdigest()},indent=2)+'\n')
