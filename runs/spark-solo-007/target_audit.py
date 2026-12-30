"""Check whether a missed first token was a close alternative for the target itself."""
from source import *
from trace_prepare import record_windows
from analysis import analyze,records
from spark_rsi.evolve import write_json
import shutil,statistics,sys
r=Path(__file__).parent;out=r/'target-audit';out.mkdir(exist_ok=True)
orig,src=sources();record_windows(src)
f='zig/src/families/dsv41/lanes.zig'
key='        const logits: []const f32 = if (greedy) &.{} else try m.roundLogits(rows.ids.len);'
replace(src,f,key,r'''        if (greedy and windows.len == 1 and wins[0].ids.len > 1) {
            const lg = try m.roundLogits(1);
            const forecast: usize = @intCast(wins[0].ids[1]);
            const top = tokens[0];
            var next: f32 = -std.math.inf(f32);
            var rank: usize = 1;
            for (lg,0..) |v,i| {
                if (i != top) next = @max(next,v);
                if (v > lg[forecast]) rank += 1;
            }
            std.debug.print("{{\"target_gap\":{d:.6},\"distance\":{d:.6},\"rank_of_draft\":{d},\"winner\":{d},\"candidate\":{d},\"name\":\"{s}\",\"q\":{d}}}\n", .{lg[top]-next,lg[top]-lg[forecast],rank,top,forecast,windows[0].stream.id,windows[0].stream.cache_len});
        }
'''+key)
(out/'trace.patch').write_bytes(patch(orig,src))
shutil.copyfile(r/'shadow/build.py',out/'build.py')
if not (out/'trace-build.json').exists():subprocess.run([sys.executable,str(out/'build.py')],check=True)
if not (out/'health-after.json').exists():subprocess.run([sys.executable,str(r/'trace_run.py'),'target-audit'],check=True)
m=analyze(out);raw=records(out,'head.log');measured=[x for x in raw if 'rank_of_draft' in x]
submitted={(x['window'],x['pos']):(x['target'][0],x['ids'][1]) for x in raw if 'window' in x and len(x['ids'])>1}
assert all(submitted[x['name'],x['q']]==(x['winner'],x['candidate']) and x['target_gap']>=0 for x in measured)
assert len(measured)==len(submitted)==m['issued']
wrong=[x for x in measured if x['candidate']!=x['winner']]
assert len(wrong)==m['issued']-m['hits']
write_json(out/'target-summary.json',dict(submitted=len(measured),wrong=len(wrong),target_rank2=sum(x['rank_of_draft']==2 for x in wrong),target_outside8=sum(x['rank_of_draft']>8 for x in wrong),target_gap_below_half=sum(x['target_gap']<.5 for x in wrong),target_gap_at_least_two=sum(x['target_gap']>=2 for x in wrong),median_target_gap=statistics.median(x['target_gap'] for x in wrong),median_target_penalty=statistics.median(x['distance'] for x in wrong)))
