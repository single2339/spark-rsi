"""Instrument only two full target forwards, using events on the existing compute stream."""
import difflib
import json
import subprocess
import tempfile
from pathlib import Path

here = Path(__file__).parent
original = Path('runs/spark-code-001/upstream')
base = here.parent.with_name('spark-code-034') / 'joint/trace.patch'
names = json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())['source_files']

with tempfile.TemporaryDirectory() as temp:
    tree = Path(temp)
    for name in names:
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((original / name).read_bytes())
    subprocess.run(['git','apply','-'], cwd=tree, input=base.read_bytes(), check=True)
    path = tree / 'zig/src/families/dsv41/model.zig'
    src = path.read_text()
    i = src.index('    pub fn fillGroup(')
    j = src.index('\n    }', i)
    body = src[i:j]
    def insert(anchor, code, before=False):
        global body
        assert body.count(anchor) == 1, anchor
        body = body.replace(anchor, code + '\n' + anchor if before else anchor + '\n' + code)
    anchor = '        const widths=[_]usize{1,16,1,16,16,1,16,1,1,16,16,16};'
    assert anchor in body
    body = body.replace(anchor, '        const widths=[_]usize{16,16,16,16,16};')
    insert('        const tile=widths[idx];', '''        const measured=idx==2 or idx==3;
        // Seven marks per stream, then two per layer after routed experts and after NCCL.
        const per_layer=inputs.len*7+2;
        const events=try m.gpa.alloc(cuda.Event, if(measured) c.layers*per_layer else 0);
        var made:usize=0;
        defer {
            for(events[0..made]) |*event| event.deinit();
            m.gpa.free(events);
        }
        for(events) |*event| {
            event.*=try cuda.Event.init(e.d,true);
            made+=1;
        }''')
    anchor='                if (e.w.layers[li].engram_wkv != null) {'
    insert(anchor, '                const mark=li*per_layer+j*7;\n                if(measured) try events[mark].record(e.s);',True)
    anchor='                try prompt.attnMixes(e, ch, li);'
    insert(anchor,'                if(measured) try events[mark+1].record(e.s);',True)
    insert(anchor,'                if(measured) try events[mark+2].record(e.s);')
    for offset, prefix in enumerate(['                try prompt.attention(', '                try prompt.gather(e, ch, ch.pa, ch.ga);',
                                   '                try prompt.ffnMixes(e, ch, li);', '                try prompt.routeMoe(e, ch, li);'],3):
        line=next(line for line in body.splitlines() if line.startswith(prefix))
        insert(line,f'                if(measured) try events[mark+{offset}].record(e.s);')
    anchor='                try e.comm.lib.check(e.comm.lib.api.ncclGroupStart(), "ncclGroupStart");'
    insert(anchor,'                if(measured) try events[(li+1)*per_layer-2].record(e.s);',True)
    insert('            for (states) |*state| prompt.endLayer(&state.ch);','            if(measured) try events[(li+1)*per_layer-1].record(e.s);')
    anchor='        std.debug.print("{{\\"group_prefill'
    insert(anchor,r'''        if(measured) {
            for(0..c.layers) |li| {
                var ms:[9]f32=@splat(0);
                const block=events[li*per_layer..][0..per_layer];
                for(0..inputs.len) |q| {
                    for(0..6) |h| ms[h]+=try cuda.Event.elapsedMs(block[q*7+h],block[q*7+h+1]);
                    if(q>0) ms[8]+=try cuda.Event.elapsedMs(block[q*7-1],block[q*7]);
                }
                ms[6]=try cuda.Event.elapsedMs(block[per_layer-3],block[per_layer-2]);
                ms[7]=try cuda.Event.elapsedMs(block[per_layer-2],block[per_layer-1]);
                if(li>0) ms[8]+=try cuda.Event.elapsedMs(events[li*per_layer-1],block[0]);
                std.debug.print("{{\"phase_group\":{d},\"layer\":{d},\"ms\":[",.{idx,li});
                for(ms,0..) |v,k| std.debug.print("{s}{d:.6}",.{if(k==0) "" else ",",v});
                std.debug.print("]}}\n",.{});
            }
        }''',True)
    path.write_text(src[:i]+body+src[j:])
    patch=''.join(''.join(difflib.unified_diff((original/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names)
    (here/'trace.patch').write_text(patch)
