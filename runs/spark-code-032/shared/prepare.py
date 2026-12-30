import difflib,json,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent
up=Path('runs/spark-code-001/upstream');rd='zig/src/families/dsv41/round.zig'
names=[*json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())['source_files'],rd]
def edit(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    for n in names:
        p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((up/n).read_bytes())
    subprocess.run(['git','apply','-'],cwd=root,input=(r.parent/'clock/trace.patch').read_bytes(),check=True)
    p=root/rd;s=p.read_text()
    s=edit(s,'        if (arm==2 or (arm==1 and next_layer)) return;','')
    at=next(l for l in s.splitlines() if 'try rd.prefetch(' in l and 'lay.hc_ffn' in l)
    hc='{ lay.hc_ffn[0], hcFnBytes(c) }';gate='{ lay.gate_w, @as(u64, c.experts) * c.hidden * 2 }'
    shared='lay.experts.shared_gate, lay.experts.shared_up'
    order='{ .'+hc+', .'+gate+', '+shared+', lay.experts.shared_down }'
    neworder=order.replace('.'+gate+', '+shared,shared+', .'+gate)
    assert order in at
    for idx,line in enumerate([at,at.replace(order,neworder),at.replace('prefetch_budget / 2','prefetch_budget')]):
        (r/f'arm{idx}.zig').write_text(line+'\n')
    s=edit(s,at,'''    const ff_ranges: [5][2]u64 = if (arm==1) .ORDER1 else .ORDER0;
    const ff_cap: u64=if (arm==2) prefetch_budget else prefetch_budget/2;
    var available=ff_cap;
    for (ff_ranges) |range| {
        const n=@min(available,range[1]);
        for ([_]u64{lay.experts.shared_gate[0],lay.experts.shared_up[0],lay.experts.shared_down[0],lay.gate_w,lay.hc_ffn[0]},0..) |ptr,j|
            if (ptr==range[0]) { ff_covered[j]+=n; };
        available-=n;
    }
    try rd.prefetch(e,&ff_ranges,ff_cap);'''.replace('ORDER1',neworder).replace('ORDER0',order))
    s=edit(s,'var sequence:usize=0;', 'var ff_covered=[_]u64{0,0,0,0,0};\nvar sequence:usize=0;')
    s=edit(s,'    const arms=[_]u32{',r'''    if (sequence>0) std.debug.print("{{\"ff_group\":{d},\"gate\":{d},\"up\":{d},\"down\":{d},\"router\":{d},\"hc\":{d}}}\n", .{sequence,ff_covered[0],ff_covered[1],ff_covered[2],ff_covered[3],ff_covered[4]});
    ff_covered=.{0,0,0,0,0};
    const arms=[_]u32{''')
    p.write_text(s)
    (r/'order.json').write_bytes((r.parent/'clock/order.json').read_bytes())
    (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(root/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
