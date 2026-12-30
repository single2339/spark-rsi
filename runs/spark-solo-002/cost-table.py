import difflib,hashlib,json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
dest=r/'COST_TABLE';dest.mkdir(exist_ok=True)
up=Path('runs/spark-code-001/upstream'); parent=Path('runs/spark-code-038/parent-source')
meta=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())
src={n:(parent/n).read_text() for n in meta['source_files']}
def digest(b):return hashlib.sha256(b).hexdigest()
def diff(base):return ''.join(''.join(difflib.unified_diff(base[n].splitlines(True),src[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in sorted(src)).encode()
original={n:(up/n).read_text() for n in src}
assert digest(diff(original))==meta['patch_sha256']
before=src.copy()
def edit(n,a,b):
    if n not in src:src[n]=before[n]=original[n]=(up/n).read_text()
    assert src[n].count(a)==1,a
    src[n]=src[n].replace(a,b)
c='zig/src/core/lanes/config.zig'
for name in ['Model','Config']:
    key=f'pub const {name} = struct {{'
    edit(c,key,key+'\n    solo_cost_ms: []const f64 = &.{},')
edit(c,'            .node_probabilities = m.draft_probabilities,','            .solo_cost_ms = m.solo_cost_ms,\n            .node_probabilities = m.draft_probabilities,')
data=json.loads((r/'oracle/results.json').read_text())
ms={int(w):1000*x['seconds']/x['rounds'] for w,x in data.items()}
cost=[ms[3]+(k-3)*(ms[5]-ms[3])/2 if k<=5 else ms[5]+(k-5)*(ms[9]-ms[5])/4 for k in range(1,10)]
n='zig/src/families/dsv41/lanes.zig'
a='            .draft_probabilities = drafting,'
edit(n,a,'            .solo_cost_ms = if (self.m.world == 2 and self.m.graphs == null and self.m.cfg.hidden == 5120) &.{'+', '.join(f'{v:.4f}' for v in cost)+'} else &.{},\n'+a)
n='zig/src/core/lanes/windows.zig'
a='    for (plans, probs, counts) |*p, chances, c| {'
edit(n,a,'''    if (plans.len == 1 and plans[0].kind == .head and plans[0].parents == null and
        e.cfg.solo_cost_ms.len > probs[0].len and probs[0].len != 0) {
        const cost = e.cfg.solo_cost_ms;
        const overhead = e.rule.overheadMs(1);
        var best = 1.0 / (cost[0] + overhead);
        var expected: f64 = 1.0;
        var best_k: u32 = 0;
        for (probs[0], 1..) |p, k| {
            if (k >= e.cfg.batch_rows) break;
            expected += p;
            const rate = expected / (cost[k] + overhead);
            if (rate > best) {
                best = rate;
                best_k = @intCast(k);
            }
        }
        if (best_k != counts[0]) {
            const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
            if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true,.monotonic))
                std.debug.print("rsi solo COST_TABLE changed {d} to {d}\\n", .{counts[0],best_k});
        }
        counts[0] = best_k;
    }
'''+a)
(dest/'increment.patch').write_bytes(diff(before))
patch=diff(original);(dest/'candidate.patch').write_bytes(patch)
write_json(dest/'proposal.json',{**meta,'target':'COST_TABLE','source_files':{n:digest(original[n].encode()) for n in src},'parent_sha256':meta['patch_sha256'],'patch_sha256':digest(patch),'solo_cost_ms':cost})
