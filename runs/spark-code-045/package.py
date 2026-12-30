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
    try promptTiles(ARG,false);
    try s.synchronize();
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(reference.ptr,out,size),"reference expert output");
    try promptTiles(ARG,true);
    try s.synchronize();
    try s.d.check(s.d.api.cuMemcpyDtoH_v2(actual.ptr,out,size),"trimmed expert output");
    if(!std.mem.eql(u8,reference,actual)) return error.ExpertTilesMismatch;
    std.debug.print("{{\\"tiles_check\\":{d},\\"bytes\\":{d}}}\\n",.{r,size});'''.replace('ARG',invoke)
    else:wrap+='    return promptTiles('+invoke+',true);'
    edit(decl,wrap+'\n}\n\n'+decl.replace('pub fn prompt(','fn promptTiles(').replace('limit: f32)','limit: f32, tight:bool)'))
    edit('    const n_gu = listLen','    var n_gu = listLen')
    edit('    const n_d = listLen','    var n_d = listLen')
    count=next(l for l in s.splitlines() if 'try launch(k.group_count' in l)
    edit(count,count+'\n    if(tight and e==385 and slots==7) {\n'+(r/'size.zig').read_text()+'    }')
    out=r/arm;out.mkdir(exist_ok=True)
    full,inc=diff(raw,{**base,n:s}),diff(base,{**base,n:s})
    (out/'candidate.patch').write_bytes(full);(out/'increment.patch').write_bytes(inc)
    write_json(out/'proposal.json',{**meta,'target':'exact-prompt-expert-tiles','hypothesis':'Use the exact number of live gate/up and down tiles from this prompt layer.','parent_sha256':meta['patch_sha256'],'patch_sha256':sha(full),'child_sha256':sha(inc)})
