"""Port the previously verified raw EXL3 microkernel to the down matrix."""
from pathlib import Path
import json,difflib,hashlib
r=Path(__file__).parent;prev=r.with_name('spark-code-027')
def once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
sh=json.loads((prev/'down-shapes.json').read_text());assert sh['ranks_agree'] and all(x['k']==1152 and x['n']==5120 and x['routed_bits'] in (2,3) for x in sh['layers'])
cu=(prev/'gate.cu').read_text()
a=cu.index('        // TensorFold folds');b=cu.index('    cp_async_wait<0>();',a)
before=cu[:a].rstrip();assert before.endswith('}')
cu=before[:-1]+'''
            // 72 K tiles: each native warp accumulates 18; reduce the four partials in order.
            const int tile_end=kt*Cfg::KSTEPS+ks+1;
            if(tile_end%18==0) {
                #pragma unroll
                for(int m=0;m<Cfg::MBLK;++m)
                    #pragma unroll
                    for(int b=0;b<Cfg::NBLK;++b)
                        #pragma unroll
                        for(int j=0;j<4;++j) {
                            total[m][b][j]=tile_end==18 ? frag_c[m][b][j] : total[m][b][j]+frag_c[m][b][j];
                            frag_c[m][b][j]=0.f;
                        }
            }
        }
    }
'''+cu[b:]
cu=once(cu,'partial[Cfg::MBLK][Cfg::NBLK]{}, total','total')
(r/'down.cu').write_text(cu)
s=(prev/'replay.zig').read_text().replace('replayGate','replayDown').replace('2 * p * i','p * d').replace('cfg[2] != 4','cfg[2] != 1').replace('mma_rows_gu','rows_rows_d').replace('sc.work_gu','sc.work_d')
s=once(s,'sc.xg, sc.xu, ex.gate_ptr, ex.up_ptr, ex.gate_k2, ex.up_k2','sc.xd, sc.xd, ex.down_ptr, ex.down_ptr, ex.down_k2, ex.down_k2')
a=s.index('        for ([_]usize{d,i,p,');b=s.index('        arm.add(work);',a)
s=s[:a]+'''        if (arm == &shared) {
            for ([_]usize{i,d,p,1,memberStride(r),sc.slots,items}) |v| i32a(arm,v);
        } else {
            for ([_]usize{i,d,p,1,4,memberStride(r),sc.slots,items}) |v| i32a(arm,v);
        }
'''+s[b:]
s=once(s,'.{1,i/mma_cols,n*2}, 256','. {1,d/128,n}, 128'.replace('. {','.{'))
s=once(s,'.{1,i/mma_cols,shared_n*2}, 256','.{1,d/128,shared_n}, 128')
s=once(s,'@intCast(i/128),.z=@intCast(2*routed_n)','@intCast(d/128),.z=@intCast(routed_n)')
s=s.replace('raw gate/up','raw down').replace('routed_bm','down_bm')
(r/'replay.zig').write_text(s)
base=Path('runs/spark-code-024/parent-src');u=Path('runs/spark-code-001/upstream')
meta=json.loads(Path('domains/spark/patches/grouped-gather-adaptive-draft/proposal.json').read_text())
src={f:(base/f).read_text() for f in meta['source_files']}
e='zig/src/families/dsv41/exl3_experts.zig';m='zig/src/families/dsv41/model.zig'
src[e]=once(src[e],'    base: cuda.Module,','    codebook: u32,\n    base: cuda.Module,')
src[e]=once(src[e],'var k: Kernels = .{ .base','var k: Kernels = .{ .codebook = codebook, .base')
src[e]=once(src[e],'pub const RoutedRows =',s+'\npub const RoutedRows =')
src[e]=once(src[e],'    if (n_d > 0) try launch(down, s, .{ 1, d / 128, n_d }, 4 * 32, &a);','    try replayDown(k, s, down, &a, &sc, r, d, i, n_d, cd, ex);')
src[m]=once(src[m],'                try exl3_experts.promptBatch','                exl3_experts.trace_layer = li;\n                try exl3_experts.promptBatch')
(r/'trace.patch').write_text(''.join(''.join(difflib.unified_diff((u/f).read_text().splitlines(True),src[f].splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in src))
