"""After the unchanged real projection, measure where the known correct token ranks in the proposed vocabulary."""
import difflib,json,subprocess,tempfile
from pathlib import Path
r=Path(__file__).parent;prev=r.parent/'lens'
up=Path('runs/spark-code-001/upstream')
patch=(prev/'trace.patch').read_bytes()
names=[l[6:] for l in patch.decode().splitlines() if l.startswith('+++ b/')]
batches=json.loads((prev/'workloads.json').read_text())[4:]
# References are consumed solely in the score readout, after logits have already been gathered.
def zig(seq):
    if isinstance(seq,list):return '.{'+','.join(zig(v) for v in seq)+'}'
    return str(seq)
table=[[q['gold']+[0]*(72-len(q['gold'])) for q in qs] for qs in batches];assert all(len(x)==72 for b in table for x in b)
with tempfile.TemporaryDirectory() as tmp:
 tree=Path(tmp)
 for n in names:
    f=tree/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes((up/n).read_bytes())
 subprocess.run(['git','apply','-'],cwd=tree,input=patch,check=True)
 p=tree/'zig/src/families/dsv41/prompt.zig';s=p.read_text()
 k='pub fn testLens('
 assert s.count(k)==1
 s=s.replace(k,'const score_reference=[6][4][72]u32'+zig(table)[1:]+';\n'+k)
 k='        var off:usize=0;'
 assert s.count(k)==1;s=s.replace(k,k+'''
        var order:[72]u32=undefined;
        const score=(arm==0 or arm%3==0);''')
 k='            off+=rows;';assert s.count(k)==1
 s=s.replace(k,'''            if(score){
                const all=try std.heap.page_allocator.alloc(f32,rows*vocab);
                defer std.heap.page_allocator.free(all);
                try e.s.synchronize();
                try e.s.d.check(e.s.d.api.cuMemcpyDtoH_v2(all.ptr,ws.row_order,all.len*4),"rank diagnostic logits");
                for(0..rows) |j| {
                    const gold=score_reference[idx][slot][off+j];
                    const scores=all[j*vocab..][0..vocab];
                    const ref=scores[gold];
                    var rank:u32=1;
                    for(scores,0..) |v,id| {
                        if(!std.math.isFinite(v)) return error.NonFiniteScore;
                        if(v>ref or (v==ref and id<gold)) rank+=1;
                    }
                    order[off+j]=rank;
                }
            }
'''+k)
 k='        var ids:[640]u32=undefined; var buf:[3500]u8=undefined;';assert s.count(k)==1
 s=s.replace(k,k+'''
        if(score) std.debug.print("{{\\"lens_rank_arm\\":{d},\\"batch\\":{d},\\"slot\\":{d},\\"order\\":\\"{s}\\"}}\\n",
           .{arm,idx,slot,std.base64.standard.Encoder.encode(&buf,std.mem.sliceAsBytes(order[0..n]))});''')
 p.write_text(s)
 (r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((up/n).read_text().splitlines(True),(tree/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n)) for n in names))
