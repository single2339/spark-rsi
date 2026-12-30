"""Three arms isolate pooled allocations and the removed copies in the same live model."""
import json, difflib, subprocess, tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream')
phase=Path('runs/spark-code-039/phases/trace.patch').read_bytes()
names=[l[6:] for l in phase.decode().splitlines() if l.startswith('+++ b/')]
schedule=[0,1,2, 0,1,2, 2,1,0, 1,0,2, 2,0,1]
(r/'schedule.json').write_text(json.dumps(schedule)+'\n')
m='zig/src/families/dsv41/model.zig'
lane=m.replace('model.zig','lanes_main.zig')
with tempfile.TemporaryDirectory() as td:
    tree=Path(td)
    for name in names:
        f=tree/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes((up/name).read_bytes())
    for patch in [phase,(r.parent/'service/increment.patch').read_bytes()]:
        subprocess.run(['git','apply','-'],input=patch,cwd=tree,check=True)
    def edit(name,a,b):
        p=tree/name;s=p.read_text();assert s.count(a)==1,a;p.write_text(s.replace(a,b))
    key=next(l for l in (tree/m).read_text().splitlines() if l.startswith('    pub fn fillGroup('))
    edit(m,key,key+r'''
        if (inputs.len!=4) return error.WrongCohort;
        const State=struct { var batch:usize=0; };
        const schedule=[_]u8{SCHED};
        const arm=schedule[State.batch % schedule.len];
        State.batch+=1;
        var copies_removed:usize=0;
        var packed:usize=0;
        defer std.debug.print("{{\"direct_arm\":{d},\"copies_removed\":{d},\"packed_layers\":{d}}}\n",.{arm,copies_removed,packed});'''.replace('SCHED',','.join(map(str,schedule))))
    for field,buf,w in [('x','x','c.hidden * 2'),('pick','pick','e.slots() * 4'),('wts','wts','e.slots() * 4'),('pm','out','c.hidden * 4')]:
        edit(m,f'const batch_{buf} = try arena.take(total * {w});',f'const batch_{buf}: u64 = if(arm!=0) try arena.take(total * {w}) else 0;')
        edit(m,f'ch.{field} = batch_{buf} + first_row * {w};',f'ch.{field} = if(arm!=0) batch_{buf} + first_row * {w} else try arena.take(n * {w});')
    edit(m,'                if (rows == total and rows <= m.ch.cap) {','                if (arm==2 and rows == total and rows <= m.ch.cap) {\n                    copies_removed+=4*inputs.len;')
    key=next(l for l in (tree/m).read_text().splitlines() if 'try exl3_experts.promptBatch(' in l)
    edit(m,key,'                    packed+=1;\n'+key)
    edit(lane,'    var batch_start = started;', '    var batch_start = started;\n    var prefilled = started;')
    key='        try ln.prefillGroup(batch[0 .. admitted - first]);'
    edit(lane,key,key+'\n        if (admitted > first) prefilled = std.Io.Timestamp.now(io, .awake);')
    key=next(l for l in (tree/lane).read_text().splitlines() if 'rsi_batch_finished' in l)
    edit(lane,key,key.replace('elapsed_ms\\":{d:.4}', 'elapsed_ms\\":{d:.4},\\"post_prefill_ms\\":{d:.4}').replace('seconds(batch_start, io) * 1000}', 'seconds(batch_start, io) * 1000, seconds(prefilled, io) * 1000}'))
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
