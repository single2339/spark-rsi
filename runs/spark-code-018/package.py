"""Apply the frozen winner to the 013 kernel, preserving the supported fallback and licenses."""
from pathlib import Path
import json,difflib,subprocess,hashlib,shutil,re
r=Path(__file__).parent;u=Path('runs/spark-code-001/upstream');p=Path('runs/spark-code-013/service')
def read(p):return json.loads(p.read_text())
chosen=read(r/'measure/summary.json')['selected']; assert chosen==read(r/'transfer/summary.json')['selected']
stage=read(r/'proposal.json')['stages'];meta=read(p/'proposal.json');src=r/'src'
def sha(data): return hashlib.sha256(data).hexdigest()
def rep(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b)
for f,h in meta['source_files'].items():
 b=(u/f).read_bytes();assert sha(b)==h
 n=src/f;n.parent.mkdir(parents=True,exist_ok=True);n.write_bytes(b)
subprocess.run(['/usr/bin/git','apply','-'],cwd=src,input=(p/'candidate.patch').read_bytes(),check=True)
parent_files={f:(src/f).read_text() for f in meta['source_files']}
f='zig/kernels/cuda/experts_prefill.cu'
cuda=(r/'gate.cu').read_text()
wanted={1:['gateMixed'],2:['gateSparse','gateDense'],3:['gateDirect']}[chosen]
for n in ['gate16','gateMixed','gateSparse','gateDense','gateDirect']:
 match=r'extern "C" __global__ __launch_bounds__\(128\) void '+n+r'\([^}]*\}\n'
 assert len(re.findall(match,cuda))==1
 if n not in wanted:cuda=re.sub(match,'',cuda)
if chosen==3:
 a=cuda.index('template<int Mode>');b=cuda.index('extern "C"',a);cuda=cuda[:a]+cuda[b:]
cuda=rep(cuda,'// Two codebook values','namespace tf_dsv41_short_gate {\n\n// Two codebook values')
for n in wanted:cuda=rep(cuda,'void '+n+'(','void tf_dsv41_'+n+'(')
(src/f).write_text((u/f).read_text()+'\n#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 1210\n'+cuda+'} // namespace tf_dsv41_short_gate\n#endif\n')
e=src/'zig/src/families/dsv41/exl3_experts.zig';s=e.read_text()
s=rep(s,'k.short_gate = module.function("tf_dsv41_gate16")','k.short_gate = module.function("tf_dsv41_'+wanted[0]+'")')
if chosen==2:
 s=rep(s,'    short_module:','    dense_gate: ?cuda.Function = null,\n    short_module:')
 s=rep(s,'            k.short_module = module;', '''            k.dense_gate = module.function("tf_dsv41_gateDense") catch {
                k.short_gate = null;
                module.unload();
                return k;
            };
            k.short_module = module;''')
needle='    for ([_]usize{ d, i, p, cgu[2], cgu[1], maxm, slots, n_gu }) |v| i32a(&a, v);\n    a.add(sc.work_gu);'
guard='k.short_gate != null and d == 5120 and i == 1152 and slots == 7 and e == 385 and\n        r <= 512 and cgu[1] == 4 and cgu[2] == 4'
s=rep(s,'    if ('+guard+') {','    if (compact_gate) {')
s=rep(s,needle,'    const compact_gate = '+guard+';\n'+needle.replace('slots, n_gu','slots, if (compact_gate) n_d else n_gu').replace('a.add(sc.work_gu)','a.add(if (compact_gate) sc.work_d else sc.work_gu)'))
s=rep(s,'dsv41 short gate tile=16 rows=','dsv41 compact gate variant='+str(chosen)+' rows=')
a=s.index('        try cuda.launch.launch(k.short_gate.?');b=s.index('    } else if (n_gu',a)
def launch(name,tiles,st,x):
 return f'''        try cuda.launch.launch(k.{name}.?, .{{
            .grid = .{{ .x = {x}, .y = @intCast(i / 128), .z = @intCast(n_d * 2) }},
            .block = .{{ .x = 128 }}, .shared = {st} * ({tiles} * 72 * 2 + 4 * 8 * 64 * 4),
        }}, s, &a);
'''
s=s[:a]+launch('short_gate',32 if chosen==1 else 16,3 if chosen==3 else stage,2 if chosen==3 else 1)+(launch('dense_gate',32,stage,1) if chosen==2 else '')+s[b:]
e.write_text(s)
delta=''.join(''.join(difflib.unified_diff((u/f).read_text().splitlines(True),(src/f).read_text().splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in sorted(meta['source_files'])).encode()
out=r/'service';out.mkdir();(out/'candidate.patch').write_bytes(delta)
increment=''.join(''.join(difflib.unified_diff(parent_files[f].splitlines(True),(src/f).read_text().splitlines(True),fromfile='a/'+f,tofile='b/'+f)) for f in sorted(parent_files)).encode()
(out/'increment.patch').write_bytes(increment)
hypotheses={1:'Use one occupancy-dependent kernel on the 32-row worklist.',2:'Split sparse and dense 32-row work items into two kernels.',3:'Reduce unused block positions by using the 32-row worklist with two 16-row blocks per item.'}
(out/'proposal.json').write_text(json.dumps({**meta,'target':'compact-expert-worklist','parent_sha256':meta['patch_sha256'],'patch_sha256':sha(delta),'hypothesis':hypotheses[chosen],'child_sha256':sha(increment),'evidence':'runs/spark-code-018/measure/summary.json','selected':chosen},indent=2)+'\n')
shutil.copy2(p/'NOTICE',out/'NOTICE');shutil.copytree(p/'licenses',out/'licenses')
