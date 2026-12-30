import difflib,hashlib,json
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent; f='zig/src/families/dsv41/';m=f+'model.zig';p=f+'prompt.zig'
published=Path('domains/spark/patches/grouped-greedy-prompt-head')
meta=json.loads((published/'proposal.json').read_text())
names=sorted(meta['source_files'])
raw={n:(Path('runs/spark-code-001/upstream')/n).read_text() for n in names}
base={n:(Path('runs/spark-code-038/parent-source')/n).read_text() for n in names}
sha=lambda x:hashlib.sha256(x).hexdigest()
def diff(a,b):return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names).encode()
assert sha(diff(raw,base))==meta['patch_sha256']
for arm in ('service','shadow'):
    s=base.copy()
    def edit(n,a,b):
        assert s[n].count(a)==1,a
        s[n]=s[n].replace(a,b)
    header='pub fn routeMoe(e: *const Engine, ch: *Chunk, li: usize) !void {'
    edit(p,header,header+'''
    var ready = false;
    try routeMoeCached(e, ch, li, &ready);
}

pub fn routeMoeCached(e: *const Engine, ch: *Chunk, li: usize, ready: *bool) !void {''')
    key='        try e.ops.f16ToF32(e.s, lay.gate_w, ch.gate_f, c.experts * d);'
    edit(p,key,'''        if (!ready.*) {
            try e.ops.f16ToF32(e.s, lay.gate_w, ch.gate_f, c.experts * d);
            ready.* = true;
        } else {
            const Notice = struct { var seen = false; };
            if (!Notice.seen) { std.debug.print("rsi reusing converted router weights\\n", .{}); Notice.seen = true; }
        }''')
    anchor='        for (0..c.layers) |li| {\n            var rows: usize = 0;'
    edit(m,anchor,anchor+'\n            var gate_ready = false;')
    key='                try prompt.routeMoe(e, ch, li);'
    replace='                try prompt.routeMoeCached(e, ch, li, &gate_ready);'
    if arm=='shadow':
        edit(p,header,(r/'shadow.zig').read_text()+'\n'+header)
        replace+='\n                try prompt.checkRouter(e,ch,li);'
    edit(m,key,replace)
    out=r/arm;out.mkdir(exist_ok=True)
    full,inc=diff(raw,s),diff(base,s)
    (out/'candidate.patch').write_bytes(full);(out/'increment.patch').write_bytes(inc)
    write_json(out/'proposal.json',{**meta,'target':'grouped-router-conversion','hypothesis':'Reuse converted router matrix across long chunks of one layer and group.', 'parent_sha256':meta['patch_sha256'],'patch_sha256':sha(full),'child_sha256':sha(inc)})
