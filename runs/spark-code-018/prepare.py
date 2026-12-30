from pathlib import Path
import json,difflib
r=Path(__file__).parent
orig=Path('runs/spark-code-013')
stage=json.loads((r/'proposal.json').read_text())['stages']
def rep(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
s=(orig/'gate.cu').read_text()
s=rep(s,'template<int G, int S> __device__ __forceinline__ void gate(', 'template<int G, int S, bool Compact=false> __device__ __forceinline__ void gate(')
s=rep(s,'* (4/G) + blockIdx.x','* ((Compact ? 2 : 4)/G) + blockIdx.x')
a=s.index('extern "C"');args=s[s.index('gate16(',a)+7:s.index(') {gate<',a)]
names='X0,X1,TP0,TP1,K2_0,K2_1,uids,ucount,members,Z,K,N,P,SK,WK,maxm,slots,nexp,work'
s=s[:s.index('extern "C"',s.index(') {gate<',a))]
s+=f'''
template<int Mode> __device__ __forceinline__ void compact({args}) {{
    const int pair = blockIdx.z % nexp;
    const int u = work[pair * 2];
    if (u < 0 || u >= ucount[0]) return;
    const int second = work[pair * 2 + 1] * 32 + 16;
    const bool dense = second < maxm && members[u * maxm + second] >= 0;
    if (dense) {{
        if constexpr (Mode != 1) gate<2,{stage},true>({names});
    }} else {{
        if constexpr (Mode != 2) gate<1,{stage},true>({names});
    }}
}}
'''
for j,n in enumerate(('gateMixed','gateSparse','gateDense')):
 s+=f'extern "C" __global__ __launch_bounds__(128) void {n}({args}) {{ compact<{j}>({names}); }}\n'
s+=f'extern "C" __global__ __launch_bounds__(128) void gateDirect({args}) {{ gate<1,3,true>({names}); }}\n'
(r/'gate.cu').write_text(s)
s=(orig/'replay.zig').read_text().replace('?[2]cuda.Function','?[5]cuda.Function').replace('cfg: [4]usize) !void','cfg: [4]usize, ex: weights.Experts) !void').replace('try module.function("gate32")','try module.function("gateMixed"), try module.function("gateSparse"), try module.function("gateDense"), try module.function("gateDirect")')
i=s.index('    const order =');j=s.index('    for (order,',i)
s=s[:i]+'''    const p=r*sc.slots;
    const nc=listLen(p,@min(p,ex.count),32);
    var compact:cuda.Args=.{};
    for ([_]u64{sc.xg,sc.xu,ex.gate_ptr,ex.up_ptr,ex.gate_k2,ex.up_k2,sc.ids,sc.count,sc.members,sc.z}) |v| compact.add(v);
    for ([_]usize{d,i,p,cfg[2],cfg[1],memberStride(r),sc.slots,nc}) |v| i32a(&compact,v);
    compact.add(sc.work_d);
    const order = switch(trace_layer%4) {
        0 => [_]u32{0,16,1,3,2,2,3,1,16,0},
        1 => [_]u32{0,1,2,16,3,3,16,2,1,0},
        2 => [_]u32{0,2,3,1,16,16,1,3,2,0},
        else => [_]u32{0,3,16,2,1,1,2,16,3,0},
    };
'''+s[j:]
i=s.index('        } else {\n            const shared:');j=s.index('        try b.record',i)
s=s[:i]+'''        } else if (size == 16) {
            try cuda.launch.launch(short_gate.?[0],.{.grid=.{.x=4,.y=@intCast(i/128),.z=@intCast(n*2)},.block=.{.x=128},.shared=3*(16*72*2+4*8*64*4)},s,args);
        } else if (size == 3) {
            try cuda.launch.launch(short_gate.?[4],.{.grid=.{.x=2,.y=@intCast(i/128),.z=@intCast(nc*2)},.block=.{.x=128},.shared=3*(16*72*2+4*8*64*4)},s,&compact);
        } else {
            const first:usize=if(size==1) 1 else 2;
            const last:usize=if(size==1) 2 else 4;
            for(first..last) |variant| {
                const tile:u32=if(variant==2) 16 else 32;
                try cuda.launch.launch(short_gate.?[variant],.{.grid=.{.x=1,.y=@intCast(i/128),.z=@intCast(nc*2)},.block=.{.x=128},.shared=STAGE*(tile*72*2+4*8*64*4)},s,&compact);
            }
        }
'''.replace('STAGE',str(stage))+s[j:]
(r/'replay.zig').write_text(s)
p=(orig/'prepare.py').read_text().replace('n_gu, cgu);','n_gu, cgu, ex);')
exec(compile(p,str(orig/'prepare.py'),'exec'),{'__file__':__file__})
