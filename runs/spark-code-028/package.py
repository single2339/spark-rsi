"""Package the preselected, verified 16-row route, keeping native shared work and fallback."""
from pathlib import Path
import difflib,hashlib,json,shutil
from spark_rsi.evolve import write_json
r=Path(__file__).parent;u=Path('runs/spark-code-001/upstream');base=Path('domains/spark/patches/grouped-gather-adaptive-draft')
def read(p):return json.loads(p.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
for split in ('train','transfer'):
    ev=read(r/split/'result.json');assert ev['chosen']=='16' and ev['gate_up_faster_both']
meta=read(base/'proposal.json')
parent={f:(Path('runs/spark-code-024/parent-src')/f).read_text() for f in meta['source_files']}
e='zig/src/families/dsv41/exl3_experts.zig';w='zig/src/families/dsv41/weights.zig';cu='zig/kernels/cuda/experts_prefill.cu'
for f in [w,cu]:
    if f not in parent:parent[f]=(u/f).read_text()
src=parent.copy()
def once(f,a,b):
    assert src[f].count(a)==1,(f,a)
    src[f]=src[f].replace(a,b)
# Preserve stock behavior for other EXL3 bit rates. Inspect these arrays once at checkpoint load.
once(w,'    k2_gu: [2]u32,','    routed_down_2_or_3_bits: bool = false,\n    k2_gu: [2]u32,')
once(w,'        x.k2_gu = .{','''        x.routed_down_2_or_3_bits = true;
        for (k2s[2 * e_count .. 3 * e_count - 1]) |width_k2| {
            if (width_k2 != 4 and width_k2 != 6) x.routed_down_2_or_3_bits = false;
        }
        x.k2_gu = .{''')
kernel=(r/'down.cu').read_text()
start=kernel.index('extern "C" __global__ __launch_bounds__(128) void routed32')
stop=kernel.index('extern "C"',start+8)
kernel=kernel[:start]+kernel[stop:]
inc=[l for l in kernel.splitlines() if l.startswith('#include <')]
kernel='\n'.join(l for l in kernel.splitlines() if not l.startswith('#include <'))
kernel=kernel.replace('void routed16(', 'void tf_exl3_down16(').replace('void sharedList(', 'void tf_exl3_shared_list(')
src[cu]+='\n#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 1210\n'+'\n'.join(dict.fromkeys(inc))+'\nnamespace tf_exl3_raw {\n'+kernel+'\n}\n#endif\n'
once(e,'    base: cuda.Module,','    routed_module: ?cuda.Module = null,\n    down_tile: cuda.Function = undefined,\n    shared_list: cuda.Function = undefined,\n    base: cuda.Module,')
once(e,'        return k;','''        if (codebook == 2 and cuda.kernels.experts_prefill.len != 0 and (d.capability(0) catch 0) == 121) {
            var module = cuda.Module.load(d, cuda.kernels.experts_prefill) catch return k;
            k.down_tile = module.function("tf_exl3_down16") catch {
                module.unload();
                return k;
            };
            k.shared_list = module.function("tf_exl3_shared_list") catch {
                module.unload();
                return k;
            };
            k.routed_module = module;
        }
        return k;''')
once(e,'        k.base.unload();','        if (k.routed_module) |*module| module.unload();\n        k.base.unload();')
once(e,'pub const RoutedRows =','var routed_kernel_seen = std.atomic.Value(bool).init(false);\n\npub const RoutedRows =')
a=src[e].index('    a = .{};',src[e].index('    // down: grid (1, D'))
b=src[e].index('\n\n',a)
old=src[e][a:b]
body='''    const use_routed = k.routed_module != null and ex.routed_down_2_or_3_bits and d == 5120 and i == 1152 and slots == 7 and e == 385 and r <= 512 and cd[1] == 4 and cd[2] == 1;
    const shared_n = (r + rows_rows_d - 1) / rows_rows_d;
    // The gate/up launch has finished reading xg on this stream.
    if (use_routed) {
        if (!routed_kernel_seen.swap(true, .monotonic)) std.debug.print("dsv41 routed down tile=16 rows={d}\\n", .{r});
        try s.d.check(s.d.api.cuMemsetD32Async(sc.xg, 0x7fffffff, 2 * shared_n, s.handle), "initialize shared down work");
        a = .{};
        for ([_]u64{ sc.work_d, sc.xg, sc.ids, sc.count }) |v| a.add(v);
        i32a(&a, n_d);
        i32a(&a, shared_n);
        try launch(k.shared_list, s, .{ (n_d+255)/256, 1, 1 }, 256, &a);
    }
    const native_n = if (use_routed) shared_n else n_d;
'''+old.replace('slots, n_d','slots, native_n').replace('a.add(sc.work_d);','a.add(if (use_routed) sc.xg else sc.work_d);').replace('if (n_d > 0)','if (native_n > 0)').replace('128, n_d','128, native_n')+'''
    if (use_routed) {
        a = .{};
        for ([_]u64{ sc.xd, sc.xd, ex.down_ptr, ex.down_ptr, ex.down_k2, ex.down_k2, sc.ids, sc.count, sc.members, sc.z }) |v| a.add(v);
        for ([_]usize{ i, d, p, 1, 4, maxm, slots, n_d }) |v| i32a(&a, v);
        a.add(sc.work_d);
        try cuda.launch.launch(k.down_tile, .{ .grid=.{.x=2,.y=@intCast(d/128),.z=@intCast(n_d)}, .block=.{.x=128}, .shared=10240 }, s, &a);
    }'''
assert 'try launch(down' in old
once(e,old,body)
def diff(inputs):
    return ''.join(''.join(difflib.unified_diff(inputs[f].splitlines(True),src[f].splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in sorted(src)).encode()
up={f:(u/f).read_text() for f in src}
out=r/'service';out.mkdir(exist_ok=True)
delta=diff(up);increment=diff(parent)
(out/'candidate.patch').write_bytes(delta);(out/'increment.patch').write_bytes(increment)
write_json(out/'proposal.json',{**meta,'source_files':{f:sha(t.encode()) for f,t in up.items() if src[f]!=t},'target':'routed-down','hypothesis':'Apply the faster exact 16-row grouped GEMM to routed down, keeping the shared expert on the native kernel.','patch_sha256':sha(delta),'child_sha256':sha(increment),'parent_sha256':meta['patch_sha256']})
(out/'licenses').mkdir(exist_ok=True)
shutil.copy(Path('runs/spark-code-027/cuda-exl3')/ 'LICENSE',out/'licenses/cuda-exl3.txt');shutil.copy(Path('runs/spark-code-027/cuda-exl3')/ 'NOTICE',out/'NOTICE')
