from pathlib import Path
import difflib,json,hashlib
r=Path(__file__).parent
u=Path('runs/spark-code-001/upstream')
accepted=Path('runs/spark-code-005/src')
pkg=Path('domains/spark/patches/grouped-prefill')
metadata=json.loads((pkg/'proposal.json').read_text())
files={k:(accepted/k).read_text() for k in metadata['source_files']}
def publish(out,data):
 import subprocess
 out.mkdir(exist_ok=True)
 parts=[]
 for k,s in data.items():
  a=(u/k).read_text()
  parts+=difflib.unified_diff(a.splitlines(True),s.splitlines(True),fromfile='a/'+k,tofile='b/'+k)
 patch=''.join(parts).encode()
 (out/'candidate.patch').write_bytes(patch)
 (out/'proposal.json').write_text(json.dumps({**metadata,'patch_sha256':hashlib.sha256(patch).hexdigest()},indent=2)+'\n')
def replace(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b)
family='zig/src/families/dsv41/'
mod=family+'model.zig';ex=family+'exl3_experts.zig'
if __name__=='__main__':
 s=files[mod];i=s.index('    pub fn fillGroup(');j=s.index('    /// The prompt\'s logits',i)
 a=s[i:j]
 before='        m.joinAhead();'
 a=replace(a,before,'''        var gt = try exl3_experts.GroupTrace.init(m.gpa, e.d, (inputs.len * 10 + 15) * c.layers + 8);
        defer gt.deinit();
        exl3_experts.group_trace = &gt;
        defer exl3_experts.group_trace = null;
        gt.layer = c.layers;
        try exl3_experts.groupMark(e.s, .begin);
'''+before)
 a=replace(a,'        for (0..c.layers) |li| {','        try exl3_experts.groupMark(e.s, .setup);\n        for (0..c.layers) |li| {\n            gt.layer = li;')
 for line,phase in [('if (li == c.layers / 2 and !try prompt.replayCut','replay'),('try prompt.engramApply','engram'),('try prompt.attnMixes','mix_attn'),('try prompt.attention','attention'),('try prompt.gather(e, ch, ch.pa','gather_a'),('try prompt.ffnMixes','mix_ffn'),('try prompt.routeMoe','route'),('for (states) |*state| try prompt.applyMoe','small_expert'),('try prompt.gather(e, ch, ch.pm','gather_m')]:
  lines=a.splitlines(True); matches=[(j,x) for j,x in enumerate(lines) if x.lstrip().startswith(line)]; assert len(matches)==1,line
  j2,x=matches[0];lines.insert(j2+1,x[:len(x)-len(x.lstrip())]+'try exl3_experts.groupMark(e.s, .'+phase+');\n');a=''.join(lines)
 a=replace(a,'        for (inputs, states, 0..) |input, *state, i| {','        gt.layer = c.layers + 1;\n        for (inputs, states, 0..) |input, *state, i| {')
 a=replace(a,'        try m.stream.synchronize();','        try exl3_experts.groupMark(e.s, .head);\n        try gt.finish(inputs.len,total,c.layers);\n        try m.stream.synchronize();')
 files[mod]=s[:i]+a+s[j:]
 s=files[ex];i=s.index('pub const RoutedRows');s=s[:i]+(r/'trace.zig').read_text()+s[i:]
 a,b=s.split('/// routed(x,',1)
 a=replace(a,'    try prompt(k, s, ex, sc, ws.x','    try groupMark(s, .pack);\n    try prompt(k, s, ex, sc, ws.x')
 a=replace(a,'        off += g.rows;\n    }\n}\n','        off += g.rows;\n    }\n    try groupMark(s, .scatter);\n}\n')
 for token,phase in [('try launch(k.rot_in','prepare'),('if (n_gu > 0) try launch(mma','gate_up'),('try launch(k.gateup_epilogue','activate'),('if (n_d > 0) try launch(down','down'),('try launch(k.down_combine','combine')]:
  ls=b.splitlines(True); hit=[j for j,v in enumerate(ls) if v.lstrip().startswith(token)];assert len(hit)==1,token
  ls.insert(hit[0]+1,'    try groupMark(s, .'+phase+');\n');b=''.join(ls)
 files[ex]=a+'/// routed(x,'+b
 publish(r/'traced',files)
