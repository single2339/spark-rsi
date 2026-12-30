"""Build two frozen diffs against the promoted parent and preserve its pack path for cut rows."""
import difflib
import hashlib
import json
from pathlib import Path
from spark_rsi.evolve import write_json

r=Path(__file__).parent
meta=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())
names=sorted(meta['source_files'])
def tree(source):return {n:(Path(source)/n).read_text() for n in names}
def diff(old,new):
    return ''.join(''.join(difflib.unified_diff(old[n].splitlines(True),new[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names).encode()
def sha(data):return hashlib.sha256(data).hexdigest()
raw=tree('runs/spark-code-001/upstream')
base=tree('runs/spark-code-038/parent-source')
assert sha(diff(raw,base))==meta['patch_sha256']
name='zig/src/families/dsv41/model.zig'
for arm in ['service','shadow']:
    s=base[name]
    def edit(a,b):
        global s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    line='        for (inputs, states) |input, *state| {'
    edit(line,'''        // Allocate each expert tensor once. Requests own consecutive disjoint rows.
        const batch_x = try arena.take(total * c.hidden * 2);
        const batch_pick = try arena.take(total * e.slots() * 4);
        const batch_wts = try arena.take(total * e.slots() * 4);
        const batch_out = try arena.take(total * c.hidden * 4);
        var first_row: usize = 0;
'''+line)
    for field,buffer,width in [('x','x','c.hidden * 2'),('pick','pick','e.slots() * 4'),('wts','wts','e.slots() * 4'),('pm','out','c.hidden * 4')]:
        edit(f'ch.{field} = try arena.take(n * {width});',f'ch.{field} = batch_{buffer} + first_row * {width};')
    edit('            ch.gm = try arena.take(n * e.world', '            first_row += n;\n            ch.gm = try arena.take(n * e.world')
    packed=next(l for l in s.splitlines() if 'try exl3_experts.promptBatch(' in l)
    before=after=''
    if arm=='shadow':
        before=packed.strip()+'''
                    const bytes = rows * c.hidden * 4;
                    const reference = try m.gpa.alloc(u8, bytes);
                    defer m.gpa.free(reference);
                    try e.s.synchronize();
                    try e.d.check(e.d.api.cuMemcpyDtoH_v2(reference.ptr, batch_out, bytes), "packed expert output");'''
        after=r'''const actual = try m.gpa.alloc(u8, bytes);
                    defer m.gpa.free(actual);
                    try e.s.synchronize();
                    try e.d.check(e.d.api.cuMemcpyDtoH_v2(actual.ptr, batch_out, bytes), "direct expert output");
                    if (!std.mem.eql(u8, actual, reference)) return error.DirectRowsMismatch;
                    std.debug.print("{{\"direct_check\":{d},\"bytes\":{d},\"avoided_copies\":{d}}}\n", .{rows,bytes,4*inputs.len});'''
    code=(r/'direct.zig').read_text().rstrip().replace('SHADOW_BEFORE',before).replace('SHADOW_AFTER',after).replace('PACKED',packed.strip())
    edit(packed,'\n'.join(l.rstrip() for l in code.splitlines() if l.strip()))
    src={**base,name:s}
    out=r/arm;out.mkdir(exist_ok=True)
    full=diff(raw,src);inc=diff(base,src)
    (out/'candidate.patch').write_bytes(full);(out/'increment.patch').write_bytes(inc)
    write_json(out/'proposal.json',{**meta,'parent_sha256':meta['patch_sha256'],'patch_sha256':sha(full),'child_sha256':sha(inc),
        'target':'direct-expert-buffers','hypothesis':'Directly consume consecutive routed input and output rows without packing; retain the packed path for cropped groups.'})
