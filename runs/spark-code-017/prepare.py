from pathlib import Path
import json, difflib, subprocess
r=Path(__file__).parent
base=Path('runs/spark-code-001/upstream')
src=r/'src'
patch=Path('runs/spark-code-016/trace.patch').read_text()
names=[l[6:] for l in patch.splitlines() if l.startswith('+++ b/')]
for f in names:
    p=src/f
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes((base/f).read_bytes())
subprocess.run(['/usr/bin/git','apply','-'],input=patch.encode(),cwd=src,check=True)
def rep(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
d='zig/src/families/dsv41/'
p=src/(d+'prompt.zig')
s=p.read_text()
t=Path('runs/spark-code-007/trace.zig').read_text()
t=rep(t,'mix_attn, attention,','mix_attn, query, window, compress, sparse, output, attention,')
s+='\n'+t
beg=s.index('pub fn attention(');end=s.index('/// kv_source_update',beg)
a=s[beg:end]
for anchor,phase in [('    // the window keys:', 'query'),('    var comp:','window'),('    try tri_attn.sparseAttn','compress'),('    // wo_a:','sparse')]:
    a=rep(a,anchor,f'    try groupMark(e.s, .{phase});\n'+anchor)
p.write_text(s[:beg]+a+s[end:])
p=src/(d+'model.zig')
s=p.read_text();beg=s.index('    pub fn fillGroup(');end=s.index("    /// The prompt's logits",beg);a=s[beg:end]
a=rep(a,'        const started = m.now();','''        var gt: prompt.GroupTrace = undefined;
        if (traced) {
            gt = try prompt.GroupTrace.init(m.gpa, e.d, (inputs.len * 16 + 12) * c.layers + 8);
            gt.layer = c.layers;
            prompt.group_trace = &gt;
        }
        defer if (traced) { prompt.group_trace=null; gt.deinit(); };
        const started = m.now();
        try prompt.groupMark(e.s,.begin);''')
a=rep(a,'        for (0..c.layers) |li| {','        try prompt.groupMark(e.s,.setup);\n        for (0..c.layers) |li| {\n            if (traced) gt.layer = li;')
for prefix,phase in [('                if (e.w.layers[li].engram_wkv','replay'),('                try prompt.attnMixes','engram'),('                try prompt.attention','mix_attn'),('                try prompt.gather(e, ch, ch.pa','output'),('                try prompt.ffnMixes','gather_a'),('                try prompt.routeMoe','mix_ffn'),('                routed[j] =','route'),('            if (traced) try events[li*2+1]','small_expert'),('                prompt.endLayer','gather_m')]:
    indent=prefix[:len(prefix)-len(prefix.lstrip())]
    a=rep(a,prefix,indent+f'try prompt.groupMark(e.s,.{phase});\n'+prefix)
a=rep(a,'        const backbone = m.now();','        const backbone = m.now();\n        if (traced) try gt.finish(inputs.len,total,c.layers);')
p.write_text(s[:beg]+a+s[end:])
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((base/f).read_text().splitlines(True),(src/f).read_text().splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in names))
