"""Build the stock-layout gate/up winner from 036 on the recommended service source."""
import hashlib,json,subprocess,tempfile,difflib,shutil
from pathlib import Path
from spark_rsi.evolve import write_json
r=Path(__file__).parent
read=lambda p:json.loads(Path(p).read_text())
prev=r.with_name('spark-code-036')
winner=read(prev/'final.json')['recommended']
base=Path('domains/spark/patches')/({'035':'grouped-greedy-prompt-head','036':'grouped-output-projections'}[winner])
meta=read(base/'proposal.json')
e='zig/src/families/dsv41/exl3_experts.zig'
cu='zig/kernels/cuda/experts_prefill.cu'
up=Path('runs/spark-code-001/upstream')
files=sorted(set(meta['source_files'])|{cu,e})
raw={f:(up/f).read_text() for f in files}
with tempfile.TemporaryDirectory() as t:
    tree=Path(t)
    for f,s in raw.items():
        p=tree/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
    subprocess.run(['git','apply','-'],cwd=tree,input=(base/'candidate.patch').read_bytes(),check=True)
    parent={f:(tree/f).read_text() for f in files}
src=parent.copy()
def replace(f,a,b):
    assert src[f].count(a)==1,a
    src[f]=src[f].replace(a,b)
cuda=(prev/'layout/gate.cu').read_text()
cuda=cuda[cuda.index('// Two codebook values'):cuda.index('extern "C" __global__ __launch_bounds__(256) void layout_blocked(')]
# Only the stock layout is built and callable in this artifact.
cuda=cuda.replace(', bool BLOCKED>', '>').replace(', KB, BLOCKED>', ', KB>').replace('true,4,false>', 'true,4>')
cuda=cuda.replace('(BLOCKED ? 4u : (size_t)NTILES)','((size_t)NTILES)').replace('(BLOCKED ? (size_t)nt0 * KT + dk * 4 + dn : (size_t)dk * NTILES + nt0 + dn)', '((size_t)dk * NTILES + nt0 + dn)').replace('void layout_stock(', 'void tf_gate64_stock(')
assert 'BLOCKED' not in cuda and 'layout_pack' not in cuda
src[cu]+='\n// TensorFold EXL3 native MMA, specialized for the installed TP2 codebook.\n#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 1210\n#include <cuda_fp16.h>\nnamespace tf_gate_mma {\n'+cuda+'\n}\n#endif\n'
replace(e,'    base: cuda.Module,','    stock_module: ?cuda.Module = null,\n    stock_gate: cuda.Function = undefined,\n    base: cuda.Module,')
replace(e,'        return k;','''        if (codebook == 2 and cuda.kernels.experts_prefill.len != 0 and (d.capability(0) catch 0) == 121) {
            var module = cuda.Module.load(d, cuda.kernels.experts_prefill) catch return k;
            k.stock_gate = module.function("tf_gate64_stock") catch {
                module.unload();
                return k;
            };
            k.stock_module = module;
        }
        return k;''')
replace(e,'        k.base.unload();','        if (k.stock_module) |*module| module.unload();\n        k.base.unload();')
replace(e,'    if (n_gu > 0) try launch(mma, s, .{ 1, i / mma_cols, n_gu * 2 }, 256, &a);','''    const native_gate = k.stock_module != null and d == 5120 and i == 1152 and e == 385 and slots == 7 and cgu[1] == 4 and cgu[2] == 4 and ex.k2_gu[0] >= 2 and ex.k2_gu[1] <= 16;
    if (native_gate) {
        const Notice = struct { var seen = std.atomic.Value(bool).init(false); };
        if (!Notice.seen.load(.monotonic) and !Notice.seen.swap(true, .monotonic))
            std.debug.print("rsi stock-layout gate64\\n", .{});
    }
    if (n_gu > 0) try launch(if (native_gate) k.stock_gate else mma, s, .{ 1, i / mma_cols, n_gu * 2 }, 256, &a);''')
diff=lambda a,b:''.join(''.join(difflib.unified_diff(a[f].splitlines(True),b[f].splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in files).encode()
sha=lambda b:hashlib.sha256(b).hexdigest()
out=r/'service';out.mkdir(exist_ok=True)
patch=diff(raw,src);inc=diff(parent,src)
(out/'increment.patch').write_bytes(inc);(out/'candidate.patch').write_bytes(patch)
write_json(out/'proposal.json',{**meta,'target':'native-stock-layout-gate64','hypothesis':read(r/'proposal.json')['change'],'parent_sha256':meta['patch_sha256'],'patch_sha256':sha(patch),'child_sha256':sha(inc),'source_files':{f:sha(raw[f].encode()) for f in files if raw[f]!=src[f]}})
shutil.copytree('runs/spark-code-013/service/licenses',out/'licenses',dirs_exist_ok=True)
(out/'NOTICE').write_text('Native gate/up MMA derives from TensorFold (Apache License 2.0), revision af26d42b1f618e9e653903a6c043448b52729c64, src/tensorfold/cuda/exl3/experts_grouped.cuh. That source credits ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp). The serving patch binds the stock-layout specialization directly on SM121. License texts are in licenses/.\n')
write_json(r/'parent.json',dict(version=winner,package=str(base),build='runs/spark-code-'+winner+'/build/builds.json'))
