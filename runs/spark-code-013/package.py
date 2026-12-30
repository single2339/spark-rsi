from pathlib import Path
import difflib,json,hashlib
r=Path(__file__).parent;p=Path('runs/spark-code-009/parent-src');u=Path('runs/spark-code-001/upstream')
m=json.loads(Path('domains/spark/patches/grouped-prefill-coalesce/proposal.json').read_text())
assert json.loads((r/'measure/summary.json').read_text())['selected']==16
stage=json.loads((r/'proposal.json').read_text())['stages']
assert stage==3
src={name:(p/name).read_text() for name in m['source_files']}
def sub(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
f='zig/kernels/cuda/experts_prefill.cu'
new=(r/'gate.cu').read_text().split('extern "C" __global__ __launch_bounds__(128) void gate32')[0]
new=sub(new,'// Two codebook values','namespace tf_dsv41_short_gate {\n\n// Two codebook values')
new=sub(new,'void gate16(','void tf_dsv41_gate16(')
src[f]=(u/f).read_text()+'\n#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 1210\n'+new+'} // namespace tf_dsv41_short_gate\n#endif\n'
f='zig/src/families/dsv41/exl3_experts.zig';s=src[f]
s=sub(s,'    base: cuda.Module,','    short_module: ?cuda.Module = null,\n    short_gate: ?cuda.Function = null,\n    base: cuda.Module,')
s=sub(s,'        return k;', '''        if (codebook == 2 and cuda.kernels.experts_prefill.len != 0 and (d.capability(0) catch 0) == 121) {
            var module = cuda.Module.load(d, cuda.kernels.experts_prefill) catch return k;
            k.short_gate = module.function("tf_dsv41_gate16") catch {
                module.unload();
                return k;
            };
            k.short_module = module;
        }
        return k;''')
s=sub(s,'        k.base.unload();','        if (k.short_module) |*module| module.unload();\n        k.base.unload();')
s=sub(s,'pub const RoutedRows =','var short_gate_seen = std.atomic.Value(bool).init(false);\n\npub const RoutedRows =')
s=sub(s,'    if (n_gu > 0) try launch(mma, s, .{ 1, i / mma_cols, n_gu * 2 }, 256, &a);','''    if (k.short_gate != null and d == 5120 and i == 1152 and slots == 7 and e == 385 and
        r <= 512 and cgu[1] == 4 and cgu[2] == 4) {
        if (!short_gate_seen.swap(true, .monotonic)) std.debug.print("dsv41 short gate tile=16 rows={d}\\n", .{r});
        try cuda.launch.launch(k.short_gate.?, .{
            .grid = .{ .x = 4, .y = @intCast(i / 128), .z = @intCast(n_gu * 2) },
            .block = .{ .x = 128 }, .shared = 3 * (16 * 72 * 2 + 4 * 8 * 64 * 4),
        }, s, &a);
    } else if (n_gu > 0) try launch(mma, s, .{ 1, i / mma_cols, n_gu * 2 }, 256, &a);''')
src[f]=s
dest=r/'service';dest.mkdir()
delta=b''.join(line for f in sorted(src) for line in difflib.diff_bytes(difflib.unified_diff,(u/f).read_bytes().splitlines(True),src[f].encode().splitlines(True),fromfile=('a/'+f).encode(),tofile=('b/'+f).encode()))
digest=lambda b:hashlib.sha256(b).hexdigest()
(dest/'candidate.patch').write_bytes(delta)
(dest/'proposal.json').write_text(json.dumps({**m,'target':'prefill-short-gate','hypothesis':'Use the exact 16-row gate/up kernel selected by two-rank layer replay.','source_files':{f:digest((u/f).read_bytes()) for f in src},'patch_sha256':digest(delta),'parent_sha256':m['patch_sha256'],'evidence':'runs/spark-code-013/measure/summary.json','verify_grouped_prefill':True},indent=2)+'\n')
