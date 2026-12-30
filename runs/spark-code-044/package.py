from pathlib import Path
import hashlib,json,difflib
from spark_rsi.evolve import write_json
r=Path(__file__).parent
meta=json.loads(Path('domains/spark/patches/grouped-greedy-prompt-head/proposal.json').read_text())
files=sorted(meta['source_files'])
raw={n:(Path('runs/spark-code-001/upstream')/n).read_text() for n in files}
base={n:(Path('runs/spark-code-038/parent-source')/n).read_text() for n in files}
def diff(a,b):
    return ''.join(''.join(difflib.unified_diff(a[n].splitlines(True),b[n].splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in files).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
assert sha(diff(raw,base))==meta['patch_sha256']
n='zig/src/families/dsv41/exl3_experts.zig'
for arm in ('service','shadow'):
    s=base[n]
    def edit(a,b):
        global s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    edit('    base: cuda.Module,','    window_capacity: usize = 0,\n    base: cuda.Module,')
    edit('        var found: u7 = 0;', '        k.window_capacity=reserveSharedWindow(d);\n        var found: u7 = 0;')
    edit('fn i32a(', (r/'window.zig').read_text()+'\nfn i32a(')
    decl=next(l for l in s.splitlines() if l.startswith('pub fn prompt('))
    invoke='k,s,ex,sc,x,x_stride,pick,wts,out,r,limit'
    wrap=decl+'\n'
    if arm=='shadow':
        wrap+='''
    const size=r*ex.dims*4;
    const allocator=std.heap.page_allocator;
    const reference=try allocator.alloc(u8,size);
    defer allocator.free(reference);
    const actual=try allocator.alloc(u8,size);
    defer allocator.free(actual);
    try promptWindow(ARG,0);
    try s.synchronize();
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(reference.ptr,out,size),"reference expert output");
    try promptWindow(ARG,k.window_capacity);
    try s.synchronize();
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(actual.ptr,out,size),"hinted expert output");
    if(!std.mem.eql(u8,reference,actual)) return error.ExpertWindowMismatch;
    std.debug.print("{{\\"window_check\\":{d},\\"bytes\\":{d}}}\\n",.{r,size});'''.replace('ARG',invoke)
    else:wrap+='    return promptWindow('+invoke+',k.window_capacity);'
    edit(decl,wrap+'\n}\n\n'+decl.replace('pub fn prompt(','fn promptWindow(').replace('limit: f32)','limit: f32, capacity:usize)'))
    for fn,sp in [('mma','gate'),('down','down')]:
        l=next(l for l in s.splitlines() if 'try launch('+fn+', s,' in l)
        edit(l,l.replace('try launch(','try launchShared(').replace('&a);',f'&a,ex.shared_{sp},capacity);'))
    out=r/arm;out.mkdir(exist_ok=True)
    full,inc=diff(raw,{**base,n:s}),diff(base,{**base,n:s})
    (out/'candidate.patch').write_bytes(full);(out/'increment.patch').write_bytes(inc)
    write_json(out/'proposal.json',{**meta,'target':'shared-expert-l2-window','hypothesis':'Prefer the actual shared gate and down weight spans per grouped prompt launch.','parent_sha256':meta['patch_sha256'],'patch_sha256':sha(full),'child_sha256':sha(inc)})
